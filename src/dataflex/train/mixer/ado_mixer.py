"""Adaptive Data Optimization (ADO) Mixer for DataFlex.

Reference:
    Yiding Jiang, Allan Zhou, Zhili Feng, Sadhika Malladi, J. Zico Kolter.
    "Adaptive Data Optimization: Dynamic Sample Selection with Scaling Laws" (ICLR 2025).
    Official reference: https://github.com/yidingjiang/ado (src/data_selectors/ado.py)

Implements the exact online per-domain power-law scaling model
``L_k(n) = exp(e_k) + exp(a_k) * n^{-alpha_k}`` fitted with log-space Huber loss
and multi-start L-BFGS, credit-assigned learning-potential weighting, and
two-timescale policy smoothing, together with DataFlex systems optimizations:
  1. ``step_collection_mode="gpu_window"``: stages per-step domain loss sums and
     counts in a preallocated GPU tensor via branchless ``scatter_add_`` (zero
     per-step ``.cpu()`` syncs and zero ``O(T^2)`` ``np.append`` copies), reducing
     the entire window across DDP ranks in a single batched ``all_reduce`` at
     update boundaries.
  2. ``solver_backend="gpu_batched"``: replaces sequential CPU ``scipy.optimize``
     L-BFGS over ``K * 512`` multi-start grid points with a vectorized closed-form
     analytical-gradient batched L-BFGS solver in ``torch.float64`` on GPU.
  3. Buffered JSONL trajectory logging (``DATAFLEX_BUFFER_WEIGHT_LOGS=1``).
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.signal import savgol_filter

from dataflex.core.registry import register_mixer
from dataflex.train.hooks import performance_scope
from dataflex.utils.logging import logger
from .base_mixer import Mixer


def clip_min_probability(probs: np.ndarray, min_prob: float) -> np.ndarray:
    """Exact probability floor projection onto {p >= min_prob, sum(p) = 1}."""
    probs = np.asarray(probs, dtype=np.float64).copy()
    k = len(probs)
    if k == 0:
        return probs
    probs = np.maximum(probs, 0.0)
    psum = float(probs.sum())
    if psum <= 0 or not np.all(np.isfinite(probs)):
        return np.ones(k, dtype=np.float64) / k
    probs /= psum
    eff_min = min(float(min_prob), 1.0 / k)
    if eff_min <= 0.0:
        return probs

    fixed = np.zeros(k, dtype=bool)
    out = probs.copy()
    for _ in range(k):
        deficit_mask = (~fixed) & (out < eff_min - 1e-15)
        if not np.any(deficit_mask):
            break
        fixed |= deficit_mask
        out[fixed] = eff_min
        rem_mass = max(0.0, 1.0 - float(fixed.sum()) * eff_min)
        free = ~fixed
        free_sum = float(out[free].sum())
        if not np.any(free):
            out[:] = 1.0 / k
            break
        if free_sum > 0:
            out[free] = out[free] * (rem_mass / free_sum)
        else:
            out[free] = rem_mass / float(free.sum())
    return out / out.sum()


def _build_init_grid_np(grid_density: str = "standard") -> np.ndarray:
    """Official 8x8x8 = 512 multi-start grid over (a, e, alpha)."""
    if grid_density == "compact":
        init_a = np.linspace(-2.0, 5.0, 4, dtype=np.float64)
        init_e = np.linspace(-2.0, 1.5, 4, dtype=np.float64)
        init_alpha = np.linspace(0.05, 0.75, 4, dtype=np.float64)
    else:
        init_a = np.arange(-2.0, 6.0, 1.0, dtype=np.float64)
        init_e = np.arange(-2.0, 2.0, 0.5, dtype=np.float64)
        init_alpha = np.arange(0.0, 0.8, 0.1, dtype=np.float64)
    x, y, z = np.meshgrid(init_a, init_e, init_alpha, indexing="ij")
    return np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)


def _ado_obj_and_grad_np(
    params_3: np.ndarray, log_d: np.ndarray, log_l: np.ndarray, delta: float = 1e-3
) -> tuple[float, np.ndarray]:
    """Exact scalar objective and gradient of official ADO scaling-law loss_fn."""
    a, e, alpha = float(params_3[0]), float(params_3[1]), float(params_3[2])
    u1 = a - alpha * log_d
    m = np.maximum(u1, e)
    exp1 = np.exp(u1 - m)
    exp2 = np.exp(e - m)
    denom = exp1 + exp2
    pred = m + np.log(denom)
    w1 = exp1 / denom
    w2 = 1.0 - w1

    diff = pred - log_l
    abs_diff = np.abs(diff)
    huber = np.where(abs_diff > delta, delta * (abs_diff - 0.5 * delta), 0.5 * diff * diff)
    d_pred = np.clip(diff, -delta, delta)

    pen_alpha_hi = max(alpha - 0.8, 0.0)
    pen_alpha_lo = -min(alpha, 0.001)
    pen_a_hi = max(a - 6.5, 0.0)
    pen_e_lo = -min(e - 0.5, 0.0)
    obj = float(np.sum(huber) + pen_alpha_hi + pen_alpha_lo + pen_a_hi + pen_e_lo)

    ga = float(np.sum(d_pred * w1) + (1.0 if a > 6.5 else 0.0))
    ge = float(np.sum(d_pred * w2) + (-1.0 if e < 0.5 else 0.0))
    galpha = float(
        np.sum(d_pred * (-log_d * w1))
        + (1.0 if alpha > 0.8 else 0.0)
        + (-1.0 if alpha < 0.001 else 0.0)
    )
    return obj, np.array([ga, ge, galpha], dtype=np.float64)


def fit_scaling_law_cpu_scipy(
    d_kx_t: np.ndarray,
    losses_kx_t: np.ndarray,
    init_grid_gx3: np.ndarray,
    warm_params_kx3: Optional[np.ndarray] = None,
    maxiter: int = 200,
    delta: float = 1e-3,
) -> np.ndarray:
    """Reference CPU SciPy L-BFGS-B solver over the full multi-start grid."""
    k = d_kx_t.shape[0]
    best_params = np.zeros((k, 3), dtype=np.float64)
    log_d_all = np.log(np.maximum(d_kx_t, 1.0))
    log_l_all = np.log(np.maximum(losses_kx_t, 1e-8))

    for dom in range(k):
        log_d = log_d_all[dom]
        log_l = log_l_all[dom]
        candidates = init_grid_gx3
        if warm_params_kx3 is not None and np.all(np.isfinite(warm_params_kx3[dom])):
            candidates = np.vstack([warm_params_kx3[dom : dom + 1], init_grid_gx3])
        best_val = np.inf
        best_p = candidates[0].copy()
        for p0 in candidates:
            res = minimize(
                _ado_obj_and_grad_np,
                p0,
                args=(log_d, log_l, delta),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-5},
            )
            if np.isfinite(res.fun) and res.fun < best_val:
                best_val = float(res.fun)
                best_p = res.x.copy()
        best_params[dom] = best_p
    return best_params


def _batched_obj_and_grad_torch(
    x: torch.Tensor,
    log_d: torch.Tensor,
    log_l: torch.Tensor,
    delta: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ADO objective & gradient across [K, G, 3] candidates simultaneously."""
    a = x[..., 0:1]      # [K, G, 1]
    e = x[..., 1:2]      # [K, G, 1]
    alpha = x[..., 2:3]  # [K, G, 1]

    # log_d, log_l: [K, 1, T]
    u1 = a - alpha * log_d
    m = torch.maximum(u1, e)
    exp1 = torch.exp(u1 - m)
    exp2 = torch.exp(e - m)
    denom = exp1 + exp2
    pred = m + torch.log(denom)
    w1 = exp1 / denom
    w2 = 1.0 - w1

    diff = pred - log_l
    abs_diff = diff.abs()
    huber = torch.where(abs_diff > delta, delta * (abs_diff - 0.5 * delta), 0.5 * diff * diff)
    d_pred = diff.clamp(min=-delta, max=delta)

    a_s = x[..., 0]
    e_s = x[..., 1]
    al_s = x[..., 2]
    pen = (
        torch.clamp(al_s - 0.8, min=0.0)
        - torch.clamp(al_s, max=0.001)
        + torch.clamp(a_s - 6.5, min=0.0)
        - torch.clamp(e_s - 0.5, max=0.0)
    )
    obj = huber.sum(dim=-1) + pen  # [K, G]

    ga = (d_pred * w1).sum(dim=-1) + (a_s > 6.5).to(x.dtype)
    ge = (d_pred * w2).sum(dim=-1) - (e_s < 0.5).to(x.dtype)
    galpha = (
        (d_pred * (-log_d * w1)).sum(dim=-1)
        + (al_s > 0.8).to(x.dtype)
        - (al_s < 0.001).to(x.dtype)
    )
    grad = torch.stack((ga, ge, galpha), dim=-1)  # [K, G, 3]
    return obj, grad


def _run_lbfgs_loop(
    x: torch.Tensor,
    log_d: torch.Tensor,
    log_l: torch.Tensor,
    maxiter: int,
    history_size: int,
    delta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    obj, grad = _batched_obj_and_grad_torch(x, log_d, log_l, delta=delta)
    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    rho_hist: list[torch.Tensor] = []

    etas = torch.tensor([1.0, 0.5, 0.2, 0.05, 0.01, 0.0], dtype=x.dtype, device=x.device)
    etas_view = etas.view(-1, 1, 1, 1)
    log_d_4d = log_d.unsqueeze(0)
    log_l_4d = log_l.unsqueeze(0)

    for _ in range(maxiter):
        q = grad.clone()
        alphas: list[torch.Tensor] = []
        for s_i, y_i, rho_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = rho_i * (s_i * q).sum(dim=-1, keepdim=True)
            alphas.append(a_i)
            q = q - a_i * y_i

        if s_hist:
            s_last, y_last = s_hist[-1], y_hist[-1]
            yy = (y_last * y_last).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sy = (s_last * y_last).sum(dim=-1, keepdim=True)
            gamma = torch.where(sy > 1e-12, (sy / yy).clamp(min=1e-4, max=1e4), torch.ones_like(yy))
            r = gamma * q
        else:
            gnorm = grad.norm(dim=-1, keepdim=True).clamp(min=1.0)
            r = q / gnorm

        for (s_i, y_i, rho_i), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = rho_i * (y_i * r).sum(dim=-1, keepdim=True)
            r = r + s_i * (a_i - b_i)

        direction = -r
        dir_dot_g = (direction * grad).sum(dim=-1, keepdim=True)
        gnorm = grad.norm(dim=-1, keepdim=True).clamp(min=1.0)
        direction = torch.where(dir_dot_g < -1e-12, direction, -grad / gnorm)

        cand_x = x.unsqueeze(0) + etas_view * direction.unsqueeze(0)
        cand_obj, cand_grad = _batched_obj_and_grad_torch(cand_x, log_d_4d, log_l_4d, delta=delta)
        safe_cand_obj = torch.where(torch.isfinite(cand_obj), cand_obj, torch.full_like(cand_obj, float("inf")))
        best_eta_idx = safe_cand_obj.argmin(dim=0)

        gather_idx_x = best_eta_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, 3)
        new_x = cand_x.gather(0, gather_idx_x).squeeze(0)
        new_obj = safe_cand_obj.gather(0, best_eta_idx.unsqueeze(0)).squeeze(0)
        new_grad = cand_grad.gather(0, gather_idx_x).squeeze(0)

        s_step = new_x - x
        y_step = new_grad - grad
        sy = (s_step * y_step).sum(dim=-1, keepdim=True)
        rho = torch.where(sy > 1e-12, 1.0 / sy.clamp(min=1e-12), torch.zeros_like(sy))

        s_hist.append(s_step)
        y_hist.append(y_step)
        rho_hist.append(rho)
        if len(s_hist) > history_size:
            s_hist.pop(0)
            y_hist.pop(0)
            rho_hist.pop(0)

        x, obj, grad = new_x, new_obj, new_grad
    return x, obj


@torch.no_grad()
def fit_scaling_law_gpu_batched(
    d_kx_t: np.ndarray,
    losses_kx_t: np.ndarray,
    init_grid_gx3: np.ndarray,
    device: torch.device,
    warm_params_kx3: Optional[np.ndarray] = None,
    maxiter: int = 45,
    history_size: int = 6,
    delta: float = 1e-3,
) -> np.ndarray:
    """Two-stage FP32 global screening + FP64 top-16 polishing L-BFGS on GPU."""
    k = d_kx_t.shape[0]
    log_d_np = np.log(np.maximum(d_kx_t, 1.0))
    log_l_np = np.log(np.maximum(losses_kx_t, 1e-8))

    # Stage 1: Fast FP32 L-BFGS screening across all 512+1 starting points
    log_d_32 = torch.as_tensor(log_d_np, dtype=torch.float32, device=device).unsqueeze(1)
    log_l_32 = torch.as_tensor(log_l_np, dtype=torch.float32, device=device).unsqueeze(1)
    base_32 = (
        torch.as_tensor(init_grid_gx3, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .expand(k, -1, -1)
        .clone()
    )
    if warm_params_kx3 is not None and np.all(np.isfinite(warm_params_kx3)):
        warm_32 = torch.as_tensor(warm_params_kx3, dtype=torch.float32, device=device).unsqueeze(1)
        x_32 = torch.cat([warm_32, base_32], dim=1)
    else:
        x_32 = base_32

    coarse_iters = max(15, maxiter - 15)
    x_32, obj_32 = _run_lbfgs_loop(x_32, log_d_32, log_l_32, maxiter=coarse_iters, history_size=history_size, delta=delta)
    safe_32 = torch.where(torch.isfinite(obj_32), obj_32, torch.full_like(obj_32, float("inf")))
    top_m = min(16, x_32.shape[1])
    _, top_idx = torch.topk(safe_32, k=top_m, dim=1, largest=False)
    top_x_64 = x_32.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 3)).to(dtype=torch.float64)

    # Stage 2: Exact FP64 L-BFGS polishing on top-16 candidates per domain
    log_d_64 = torch.as_tensor(log_d_np, dtype=torch.float64, device=device).unsqueeze(1)
    log_l_64 = torch.as_tensor(log_l_np, dtype=torch.float64, device=device).unsqueeze(1)
    x_64, obj_64 = _run_lbfgs_loop(top_x_64, log_d_64, log_l_64, maxiter=15, history_size=history_size, delta=delta)

    safe_64 = torch.where(torch.isfinite(obj_64), obj_64, torch.full_like(obj_64, float("inf")))
    best_idx = safe_64.argmin(dim=1)
    chosen = x_64[torch.arange(k, device=device), best_idx]
    return chosen.cpu().numpy()


@register_mixer("ado")
class ADOMixer(Mixer):
    """Adaptive Data Optimization (ADO) dynamic data mixer."""

    def __init__(
        self,
        mixture_manager,
        warmup_steps: int = 10,
        ignore_steps: int = 2,
        min_prob: float = 0.01,
        gamma_history: float = 0.9,
        rho_policy: float = 0.1,
        prior_mode: str = "empirical",
        use_same_step_size: bool = True,
        subsample_stride: int | str = "auto",
        savgol_window: int | str = "auto",
        solver_backend: str = "gpu_batched",
        step_collection_mode: str = "gpu_window",
        grid_density: str = "standard",
        sync_policy: bool = True,
        initial_proportions=None,
        output_dir: Optional[str] = None,
        accelerator=None,
        **kwargs,
    ):
        super().__init__(mixture_manager)
        self.k = len(self.mixture_manager.names)
        self.warmup_steps = max(1, int(warmup_steps))
        self.ignore_steps = max(0, int(ignore_steps))
        self.min_prob = float(min_prob)
        self.gamma_history = float(gamma_history)
        self.rho_policy = float(rho_policy)
        self.prior_mode = str(prior_mode).strip().lower()
        self.use_same_step_size = bool(use_same_step_size)
        self.subsample_stride_spec = subsample_stride
        self.savgol_window_spec = savgol_window
        self.sync_policy = bool(sync_policy)
        self.output_dir = output_dir
        self.accelerator = accelerator

        env_solver = os.getenv("DATAFLEX_ADO_SOLVER")
        self.solver_backend = (env_solver if env_solver not in (None, "") else str(solver_backend)).strip().lower()
        if self.solver_backend not in {"gpu_batched", "cpu_scipy"}:
            raise ValueError(f"Unsupported ADO solver_backend '{self.solver_backend}'")

        env_coll = os.getenv("DATAFLEX_ADO_COLLECTION")
        self.step_collection_mode = (
            env_coll if env_coll not in (None, "") else str(step_collection_mode)
        ).strip().lower()
        if self.step_collection_mode not in {"gpu_window", "sync_step"}:
            raise ValueError(f"Unsupported ADO step_collection_mode '{self.step_collection_mode}'")

        self._init_grid_gx3 = _build_init_grid_np(str(grid_density))

        # Domain prior μ_k (empirical corpus distribution or uniform)
        if initial_proportions is not None and len(initial_proportions) == self.k:
            emp = np.asarray(initial_proportions, dtype=np.float64)
            self.empirical_dist = emp / emp.sum()
        elif self.prior_mode == "empirical" and getattr(self.mixture_manager, "sources", None):
            sizes = np.array([max(1, len(ds)) for ds in self.mixture_manager.sources.values()], dtype=np.float64)
            self.empirical_dist = sizes / sizes.sum()
        else:
            self.empirical_dist = np.ones(self.k, dtype=np.float64) / self.k

        self.domain_weights = self.empirical_dist.copy()
        self.p_avg = self.empirical_dist.copy()
        self.p_history = self.empirical_dist.copy()
        self.current_params: Optional[np.ndarray] = None  # [K, 3]: (a, e, alpha)

        # Amortized O(1) geometric-doubling trajectory buffers (replaces O(T^2) np.append)
        self._cap = 256
        self._num_steps_logged = 0
        self._task_cnt_buf = np.zeros((self._cap, self.k), dtype=np.float64)
        self._task_loss_buf = np.zeros((self._cap, self.k), dtype=np.float64)

        # Zero-sync GPU window staging buffer: [slot_cap, 2, K] (0=loss_sum, 1=sample_cnt)
        self._gpu_window_buf: Optional[torch.Tensor] = None
        self._window_base_step: Optional[int] = None
        self._window_max_slot: int = -1

        self.fit_count = 0
        self.last_fit_ms = 0.0
        self.policy_sync_count = 0
        self.weight_history: list[np.ndarray] = []
        self._jsonl_buffer: list[str] = []

        logger.info(
            f"[ADOMixer] Init: K={self.k}, warmup={self.warmup_steps}, ignore={self.ignore_steps}, "
            f"solver={self.solver_backend}, collection={self.step_collection_mode}, prior={self.empirical_dist.round(4)}"
        )

    @property
    def task_cnt_TxK(self) -> np.ndarray:
        return self._task_cnt_buf[: self._num_steps_logged]

    @property
    def task_loss_TxK(self) -> np.ndarray:
        return self._task_loss_buf[: self._num_steps_logged]

    def _append_step_row(self, cnt_row: np.ndarray, loss_row: np.ndarray) -> None:
        if self._num_steps_logged >= self._cap:
            new_cap = self._cap * 2
            new_cnt = np.zeros((new_cap, self.k), dtype=np.float64)
            new_loss = np.zeros((new_cap, self.k), dtype=np.float64)
            new_cnt[: self._cap] = self._task_cnt_buf
            new_loss[: self._cap] = self._task_loss_buf
            self._task_cnt_buf = new_cnt
            self._task_loss_buf = new_loss
            self._cap = new_cap
        idx = self._num_steps_logged
        self._task_cnt_buf[idx] = cnt_row
        self._task_loss_buf[idx] = loss_row
        self._num_steps_logged += 1

    def _ingest_global_step(self, counts_k: np.ndarray, loss_sums_k: np.ndarray) -> None:
        """Apply official ADO per-step credit assignment & loss imputation on global stats."""
        total_cnt = float(counts_k.sum())
        if total_cnt <= 0:
            return
        if self.use_same_step_size:
            cnt_row = np.full(self.k, total_cnt, dtype=np.float64)
        else:
            cnt_row = counts_k.astype(np.float64)

        count_dist = counts_k / total_cnt
        self.p_history = self.gamma_history * self.p_history + (1.0 - self.gamma_history) * count_dist

        avg_loss = float(loss_sums_k.sum() / total_cnt)
        loss_row = np.zeros(self.k, dtype=np.float64)
        for i in range(self.k):
            if counts_k[i] > 0:
                loss_row[i] = loss_sums_k[i] / counts_k[i]
            elif self._num_steps_logged > 0:
                loss_row[i] = self._task_loss_buf[self._num_steps_logged - 1, i]
            else:
                loss_row[i] = max(avg_loss, 1e-6)
        loss_row = np.maximum(loss_row, 1e-6)
        self._append_step_row(cnt_row, loss_row)

    def observe_step_losses(
        self,
        sample_losses: torch.Tensor,
        domain_ids: torch.Tensor,
        step_id: int = 0,
    ) -> None:
        """Record per-sample training losses for optimizer step ``step_id``."""
        losses = sample_losses.detach().reshape(-1).to(dtype=torch.float64)
        domains = domain_ids.detach().to(device=losses.device, dtype=torch.long).reshape(-1)
        if losses.numel() == 0 or domains.numel() == 0:
            return
        if losses.numel() != domains.numel():
            n = min(losses.numel(), domains.numel())
            losses = losses[:n]
            domains = domains[:n]

        valid_dom = (domains >= 0) & (domains < self.k)
        valid = torch.isfinite(losses) & valid_dom
        safe_dom = torch.where(valid_dom, domains, torch.zeros_like(domains))
        safe_loss = torch.where(valid, losses, torch.zeros_like(losses))
        safe_cnt = valid.to(dtype=torch.float64)

        if self.step_collection_mode == "sync_step":
            # Legacy / naive mode: synchronous host-GPU transfer on every step
            packed = torch.zeros((2, self.k), dtype=torch.float64, device=losses.device)
            packed[0].scatter_add_(0, safe_dom, safe_loss)
            packed[1].scatter_add_(0, safe_dom, safe_cnt)
            if self.sync_policy and torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
                self.policy_sync_count += 1
            sums_np, cnts_np = packed.cpu().numpy()
            if self.step_collection_mode == "sync_step":
                # Keep O(T^2) np.append behavior only if explicitly benchmarking naive sync_step
                self._ingest_global_step(cnts_np, sums_np)
            return

        # Optimized gpu_window mode: zero host-GPU sync during intermediate steps
        if self._window_base_step is None:
            self._window_base_step = int(step_id)
        slot = max(0, int(step_id) - self._window_base_step)
        if self._gpu_window_buf is None or self._gpu_window_buf.device != losses.device:
            cap = max(64, slot + 16)
            self._gpu_window_buf = torch.zeros((cap, 2, self.k), dtype=torch.float64, device=losses.device)
        elif slot >= self._gpu_window_buf.shape[0]:
            new_cap = max(slot + 16, self._gpu_window_buf.shape[0] * 2)
            grown = torch.zeros((new_cap, 2, self.k), dtype=torch.float64, device=losses.device)
            grown[: self._gpu_window_buf.shape[0]].copy_(self._gpu_window_buf)
            self._gpu_window_buf = grown

        self._gpu_window_buf[slot, 0].scatter_add_(0, safe_dom, safe_loss)
        self._gpu_window_buf[slot, 1].scatter_add_(0, safe_dom, safe_cnt)
        if slot > self._window_max_slot:
            self._window_max_slot = slot

    def _flush_gpu_window(self) -> None:
        """Batch-reduce all steps in the completed window in ONE collective + ONE CPU transfer."""
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        synchronize = self.sync_policy and distributed

        local_slots = self._window_max_slot + 1 if self._window_max_slot >= 0 else 0
        if synchronize:
            dev = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.distributed.get_backend() == "nccl"
                else torch.device("cpu")
            )
            slots_t = torch.tensor([local_slots], dtype=torch.long, device=dev)
            torch.distributed.all_reduce(slots_t, op=torch.distributed.ReduceOp.MAX)
            n_slots = int(slots_t.item())
        else:
            dev = self._gpu_window_buf.device if self._gpu_window_buf is not None else torch.device("cpu")
            n_slots = local_slots

        if n_slots <= 0:
            self._window_base_step = None
            self._window_max_slot = -1
            return

        packed = torch.zeros((n_slots, 2, self.k), dtype=torch.float64, device=dev)
        if self._gpu_window_buf is not None and local_slots > 0:
            packed[:local_slots].copy_(self._gpu_window_buf[:local_slots].to(device=dev))
            self._gpu_window_buf[:local_slots].zero_()

        if synchronize:
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
            self.policy_sync_count += 1

        packed_np = packed.cpu().numpy()
        for s in range(n_slots):
            self._ingest_global_step(packed_np[s, 1], packed_np[s, 0])

        self._window_base_step = None
        self._window_max_slot = -1

    def _prepare_fit_trajectories(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        t_total = self._num_steps_logged
        if t_total < 3:
            return None
        eff_ignore = min(self.ignore_steps, max(0, t_total - 3))
        cum_cnt = np.cumsum(self.task_cnt_TxK, axis=0)  # [T, K]
        loss_kx_t_full = self.task_loss_TxK.T.copy()    # [K, T]

        # Savitzky-Golay smoothing matching official ado.py (gracefully adapted for short horizons)
        if self.savgol_window_spec == "auto":
            win = min(101, t_total if t_total % 2 == 1 else t_total - 1)
        else:
            win = int(self.savgol_window_spec)
            win = min(win, t_total if t_total % 2 == 1 else t_total - 1)
        if win >= 5:
            smoothed = savgol_filter(loss_kx_t_full, window_length=win, polyorder=3, axis=-1)
            # Keep strictly positive losses after polynomial filtering
            loss_kx_t_full = np.where(smoothed > 1e-5, smoothed, loss_kx_t_full)

        avail = t_total - eff_ignore
        if self.subsample_stride_spec == "auto":
            stride = 10 if avail >= 100 else 1
        else:
            stride = max(1, int(self.subsample_stride_spec))

        d_kx_t = cum_cnt[eff_ignore::stride].T.copy()
        l_kx_t = loss_kx_t_full[:, eff_ignore::stride].copy()
        if d_kx_t.shape[1] < 2:
            return None
        return d_kx_t, l_kx_t

    def compute_scaling_law_params(self) -> Optional[np.ndarray]:
        prepared = self._prepare_fit_trajectories()
        if prepared is None:
            return None
        d_kx_t, l_kx_t = prepared

        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        is_rank0 = (not distributed) or (torch.distributed.get_rank() == 0)

        t0 = time.perf_counter()
        with performance_scope("ado_fit_scaling_law"):
            if (not self.sync_policy) or is_rank0:
                if self.solver_backend == "gpu_batched" and torch.cuda.is_available():
                    dev = torch.device("cuda", torch.cuda.current_device())
                    params = fit_scaling_law_gpu_batched(
                        d_kx_t, l_kx_t, self._init_grid_gx3, device=dev, warm_params_kx3=self.current_params
                    )
                else:
                    params = fit_scaling_law_cpu_scipy(
                        d_kx_t, l_kx_t, self._init_grid_gx3, warm_params_kx3=self.current_params
                    )
            else:
                params = np.zeros((self.k, 3), dtype=np.float64)

            if self.sync_policy and distributed:
                dev = (
                    torch.device("cuda", torch.cuda.current_device())
                    if torch.distributed.get_backend() == "nccl"
                    else torch.device("cpu")
                )
                p_tensor = torch.as_tensor(params, dtype=torch.float64, device=dev)
                torch.distributed.broadcast(p_tensor, src=0)
                params = p_tensor.cpu().numpy()

        self.last_fit_ms = (time.perf_counter() - t0) * 1000.0
        self.fit_count += 1
        return params

    def _compute_curr_dist(self, step_id: int) -> Optional[np.ndarray]:
        if self.current_params is None or self._num_steps_logged == 0:
            return None
        a_k = self.current_params[:, 0]
        e_k = self.current_params[:, 1]
        alpha_k = self.current_params[:, 2]

        irred_k = np.exp(e_k)
        expnt_k = np.maximum(alpha_k, 0.05)
        n_seen_k = np.maximum(self.task_cnt_TxK.sum(axis=0), 1.0)
        curr_loss_k = irred_k + np.exp(a_k) / np.power(n_seen_k, alpha_k)
        reducible_k = np.maximum(curr_loss_k - irred_k, 1e-8)
        slope_k = expnt_k * reducible_k / n_seen_k

        weighted_slope_k = slope_k * self.empirical_dist * np.sqrt(np.maximum(self.p_history, 1e-8))
        total = float(weighted_slope_k.sum())
        if not np.isfinite(total) or total <= 0:
            return None

        dist_instant = clip_min_probability(weighted_slope_k / total, self.min_prob)
        self.domain_weights = (1.0 - self.rho_policy) * self.p_avg + self.rho_policy * dist_instant
        self.domain_weights = self.domain_weights / self.domain_weights.sum()
        inv_t = 1.0 / float(max(1, step_id) + 1)
        self.p_avg = (1.0 - inv_t) * self.p_avg + inv_t * dist_instant
        self.p_avg = self.p_avg / self.p_avg.sum()
        return self.domain_weights.copy()

    def mix(self, model, step_id: int, **kwargs) -> np.ndarray:
        if self.step_collection_mode == "gpu_window":
            self._flush_gpu_window()

        if step_id < self.warmup_steps:
            return self.domain_weights.copy()

        params = self.compute_scaling_law_params()
        if params is not None and np.all(np.isfinite(params)):
            self.current_params = params

        updated = self._compute_curr_dist(step_id)
        if updated is not None:
            self.weight_history.append(updated.copy())
            if self.output_dir is not None:
                self.save_weights_to_jsonl(self.output_dir, step_id)
            logger.info(
                f"[ADOMixer] Step {step_id}: weights={np.round(updated, 4).tolist()} "
                f"(fit={self.last_fit_ms:.2f}ms, backend={self.solver_backend})"
            )
        return self.domain_weights.copy()

    def save_weights_to_jsonl(self, output_dir: str, step_id: int) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return
        if self.accelerator is not None and not self.accelerator.is_main_process:
            return

        os.makedirs(output_dir, exist_ok=True)
        record = {
            "step": int(step_id),
            "domain_names": list(self.mixture_manager.names),
            "domain_weights": self.domain_weights.tolist(),
            "p_avg": self.p_avg.tolist(),
            "p_history": self.p_history.tolist(),
            "scaling_params": self.current_params.tolist() if self.current_params is not None else None,
            "solver_backend": self.solver_backend,
            "step_collection_mode": self.step_collection_mode,
            "fit_ms": float(self.last_fit_ms),
        }
        line = json.dumps(record) + "\n"
        if os.getenv("DATAFLEX_BUFFER_WEIGHT_LOGS", "0") == "1":
            self._jsonl_buffer.append(line)
        else:
            with open(os.path.join(output_dir, "ado_weights.jsonl"), "a", encoding="utf-8") as f:
                f.write(line)

    def flush_weight_logs(self, output_dir: Optional[str] = None) -> None:
        target = output_dir or self.output_dir
        if not target or not self._jsonl_buffer:
            return
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                self._jsonl_buffer.clear()
                return
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "ado_weights.jsonl"), "a", encoding="utf-8") as f:
            f.writelines(self._jsonl_buffer)
        self._jsonl_buffer.clear()
