import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dataflex.core.registry import REGISTRY
from dataflex.train.mixer.ado_mixer import (
    ADOMixer,
    _ado_obj_and_grad_np,
    _batched_obj_and_grad_torch,
    _build_init_grid_np,
    clip_min_probability,
    fit_scaling_law_cpu_scipy,
    fit_scaling_law_gpu_batched,
)


def _ddp_ado_worker(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mm = SimpleNamespace(names=["wiki", "c4", "code"], sources={"wiki": [0] * 50, "c4": [0] * 30, "code": [0] * 20})
        mixer = ADOMixer(
            mixture_manager=mm,
            warmup_steps=4,
            ignore_steps=1,
            solver_backend="cpu_scipy",
            step_collection_mode="gpu_window",
            grid_density="compact",
            sync_policy=True,
        )
        # Simulate 6 steps where rank 0 and rank 1 sample different domains
        for step in range(6):
            if rank == 0:
                losses = torch.tensor([4.5 - 0.15 * step, 3.2 - 0.02 * step], dtype=torch.float32)
                doms = torch.tensor([0, 1], dtype=torch.long)
            else:
                losses = torch.tensor([5.0 - 0.25 * step, 4.4 - 0.14 * step], dtype=torch.float32)
                doms = torch.tensor([2, 0], dtype=torch.long)
            mixer.observe_step_losses(losses, doms, step_id=step)

        weights = mixer.mix(model=None, step_id=6)
        payload = {
            f"rank_{rank}_weights": weights.tolist(),
            f"rank_{rank}_cnt": mixer.task_cnt_TxK.tolist(),
            f"rank_{rank}_loss": mixer.task_loss_TxK.tolist(),
        }
        with open(f"{out_file}.{rank}", "w", encoding="utf-8") as f:
            json.dump(payload, f)
    finally:
        dist.destroy_process_group()


class TestADOMixer(unittest.TestCase):
    def test_registry_builds_ado_mixer(self):
        mm = SimpleNamespace(names=["a", "b"], sources={"a": [0] * 10, "b": [0] * 30})
        mixer = REGISTRY.build("mixer", "ado", runtime={}, cfg={"mixture_manager": mm, "warmup_steps": 4})
        self.assertIsInstance(mixer, ADOMixer)
        np.testing.assert_allclose(mixer.empirical_dist, np.array([0.25, 0.75]))

    def test_analytical_gradients_match_finite_difference(self):
        rng = np.random.default_rng(42)
        d = np.cumsum(rng.uniform(4.0, 16.0, size=(2, 25)), axis=1)
        losses = 2.0 + 3.5 * np.power(d, -0.35)
        log_d = np.log(d)
        log_l = np.log(losses)

        pts = np.array(
            [
                [1.2, 0.7, 0.35],
                [7.0, 0.2, -0.05],  # exercises penalty branches
                [-0.5, 1.1, 0.90],  # exercises alpha > 0.8 branch
            ],
            dtype=np.float64,
        )
        _, grad_torch = _batched_obj_and_grad_torch(
            torch.as_tensor(np.broadcast_to(pts[None], (2, 3, 3)).copy()),
            torch.as_tensor(log_d[:, None, :]),
            torch.as_tensor(log_l[:, None, :]),
        )
        eps = 1e-6
        for k in range(2):
            for g in range(3):
                val0, grad_np = _ado_obj_and_grad_np(pts[g], log_d[k], log_l[k])
                fd = np.zeros(3, dtype=np.float64)
                for j in range(3):
                    p_plus = pts[g].copy()
                    p_minus = pts[g].copy()
                    p_plus[j] += eps
                    p_minus[j] -= eps
                    v_plus, _ = _ado_obj_and_grad_np(p_plus, log_d[k], log_l[k])
                    v_minus, _ = _ado_obj_and_grad_np(p_minus, log_d[k], log_l[k])
                    fd[j] = (v_plus - v_minus) / (2.0 * eps)
                np.testing.assert_allclose(grad_np, fd, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(grad_torch[k, g].numpy(), grad_np, rtol=1e-9, atol=1e-9)
                _ = val0

    def test_gpu_batched_solver_matches_scipy_and_prioritizes_steep_domain(self):
        n_steps = 40
        d = np.broadcast_to(np.arange(1, n_steps + 1, dtype=np.float64) * 8.0, (2, n_steps)).copy()
        # Domain 0: fast decay / high reducible loss; Domain 1: nearly flat / saturated
        l0 = np.exp(0.7) + np.exp(2.2) * np.power(d[0], -0.45)
        l1 = np.exp(1.1) + np.exp(-0.8) * np.power(d[1], -0.08)
        losses = np.stack([l0, l1], axis=0)

        grid = _build_init_grid_np("standard")
        t0 = time.perf_counter()
        p_scipy = fit_scaling_law_cpu_scipy(d, losses, grid)
        scipy_ms = (time.perf_counter() - t0) * 1000.0

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # Warmup call
        _ = fit_scaling_law_gpu_batched(d, losses, grid, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        p_batched = fit_scaling_law_gpu_batched(d, losses, grid, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        batched_ms = (time.perf_counter() - t1) * 1000.0

        # Compare achieved objective values (power-law parameters can have flat valleys, objective must match!)
        for k in range(2):
            obj_scipy, _ = _ado_obj_and_grad_np(p_scipy[k], np.log(d[k]), np.log(losses[k]))
            obj_batch, _ = _ado_obj_and_grad_np(p_batched[k], np.log(d[k]), np.log(losses[k]))
            self.assertAlmostEqual(obj_batch, obj_scipy, places=2)

        if dev.type == "cuda":
            self.assertLess(batched_ms, scipy_ms)

        # Verify ADOMixer shifts probability above uniform (0.5) toward the steep-learning domain 0
        mm = SimpleNamespace(names=["steep", "flat"], sources={"steep": [0] * 50, "flat": [0] * 50})
        with tempfile.TemporaryDirectory() as tmpdir, patch_env({"DATAFLEX_BUFFER_WEIGHT_LOGS": "1"}):
            mixer = ADOMixer(
                mixture_manager=mm,
                warmup_steps=5,
                ignore_steps=2,
                solver_backend="gpu_batched",
                step_collection_mode="gpu_window",
                output_dir=tmpdir,
            )
            for s in range(n_steps):
                mixer.observe_step_losses(
                    torch.tensor([l0[s], l1[s]], dtype=torch.float32, device=dev),
                    torch.tensor([0, 1], dtype=torch.long, device=dev),
                    step_id=s,
                )
            w = mixer.mix(model=None, step_id=n_steps)
            self.assertGreater(w[0], w[1])
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
            mixer.flush_weight_logs()
            log_lines = (Path(tmpdir) / "ado_weights.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(log_lines), 1)

    def test_gpu_window_matches_sync_step_and_ddp_ranks_agree(self):
        mm = SimpleNamespace(names=["d0", "d1"], sources={"d0": [0] * 20, "d1": [0] * 20})
        m_sync = ADOMixer(
            mixture_manager=mm,
            warmup_steps=4,
            ignore_steps=1,
            solver_backend="cpu_scipy",
            step_collection_mode="sync_step",
            grid_density="compact",
        )
        m_win = ADOMixer(
            mixture_manager=mm,
            warmup_steps=4,
            ignore_steps=1,
            solver_backend="cpu_scipy",
            step_collection_mode="gpu_window",
            grid_density="compact",
        )
        for s in range(8):
            losses = torch.tensor([5.0 - 0.2 * s, 3.8 - 0.05 * s], dtype=torch.float64)
            doms = torch.tensor([0, 1], dtype=torch.long)
            m_sync.observe_step_losses(losses, doms, step_id=s)
            m_win.observe_step_losses(losses, doms, step_id=s)

        w_sync = m_sync.mix(model=None, step_id=8)
        w_win = m_win.mix(model=None, step_id=8)
        np.testing.assert_allclose(m_win.task_loss_TxK, m_sync.task_loss_TxK, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(w_win, w_sync, rtol=1e-6, atol=1e-6)

        # 2-rank DDP consensus check
        with tempfile.TemporaryDirectory() as tmpdir:
            init_file = os.path.join(tmpdir, "ddp_init")
            out_file = os.path.join(tmpdir, "out.json")
            mp.spawn(_ddp_ado_worker, args=(2, init_file, out_file), nprocs=2, join=True)
            r0 = json.loads(Path(f"{out_file}.0").read_text(encoding="utf-8"))
            r1 = json.loads(Path(f"{out_file}.1").read_text(encoding="utf-8"))
            np.testing.assert_allclose(r0["rank_0_cnt"], r1["rank_1_cnt"])
            np.testing.assert_allclose(r0["rank_0_loss"], r1["rank_1_loss"])
            np.testing.assert_allclose(r0["rank_0_weights"], r1["rank_1_weights"])

    def test_clip_min_probability_floor(self):
        p = clip_min_probability(np.array([0.999, 0.001, 0.0]), min_prob=0.05)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=7)
        self.assertTrue(np.all(p >= 0.05 - 1e-6))


class patch_env:
    def __init__(self, updates: dict[str, str]):
        self.updates = updates
        self.prev: dict[str, str | None] = {}

    def __enter__(self):
        for k, v in self.updates.items():
            self.prev[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, exc_type, exc, tb):
        for k, old in self.prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


if __name__ == "__main__":
    unittest.main()
