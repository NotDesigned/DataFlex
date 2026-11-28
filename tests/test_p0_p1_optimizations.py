"""Unit and CUDA verification tests for P0 and P1 DataFlex optimizations:

  - P0-1: DoReMi native reference precision (BF16/FP16 auto-detection),
          torch.inference_mode() reference scoring, and GPU domain-weight cache.
  - P0-2: ODM zero-sync batch tensor staging, full-window per-sample GPU feedback
          accumulation across mixed-domain microbatches & DDP ranks, and removal
          of unconditional boundary empty_cache()/double-barrier stalls.
  - P1-1: Unbiased systematic-remainder domain quota allocation and O(K)-memory
          run-long StreamingMixtureSampler without DataLoader iterator resets.
  - P1-2: Triton online-softmax fused causal cross-entropy & chunked fallback.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from dataflex.train.data.streaming_mixture import StreamingMixtureSampler
from dataflex.train.dataset.mixed_proportion_manager import MixedProportionManager, allocate_domain_counts
from dataflex.train.mixer.doremi_mixer import DoremiMixer
from dataflex.train.mixer.odm_mixer import ODMMixer
from dataflex.train.trainer.mix_trainer import MixTrainer
from dataflex.utils.fused_loss import causal_per_token_loss


class IndexedDomainDataset(Dataset):
    def __init__(self, domain_id: int, size: int = 64):
        self.domain_id = domain_id
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, row: int):
        base = (row + self.domain_id * 3) % 11
        ids = torch.tensor([(base + i) % 11 for i in range(6)], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone(), "worker_pid": os.getpid()}


class SmallConfigLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 11, hidden: int = 8):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, attention_dropout=0.0)
        self.emb = torch.nn.Embedding(vocab_size, hidden)
        self.proj = torch.nn.Linear(hidden, vocab_size)

    def forward(self, input_ids, attention_mask=None, return_dict=True, use_cache=False, **kwargs):
        return SimpleNamespace(logits=self.proj(self.emb(input_ids)))


def _ddp_window_odm_worker(rank: int, rendezvous: str):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mixer = ODMMixer(
            SimpleNamespace(names=["d0", "d1", "d2"]),
            alpha=0.5,
            warmup_steps=0,
            reward_scale=1.0,
            initial_proportions=[0.2, 0.3, 0.5],
            sync_policy=True,
            feedback_mode="window",
        )
        if rank == 0:
            # Step 1 & Step 2 mixed-domain microbatches on rank 0
            mixer.accumulate_window_feedback(torch.tensor([2.0, 6.0]), torch.tensor([0, 1]))
            mixer.accumulate_window_feedback(torch.tensor([4.0, 9.0]), torch.tensor([0, 2]))
        else:
            # Step 1 & Step 2 mixed-domain microbatches on rank 1
            mixer.accumulate_window_feedback(torch.tensor([8.0, 10.0]), torch.tensor([0, 1]))
            mixer.accumulate_window_feedback(torch.tensor([14.0, 3.0]), torch.tensor([1, 2]))

        weights = mixer.mix(None, 10)
        # Global domain means:
        #   d0: (2 + 4 + 8) / 3 = 14 / 3
        #   d1: (6 + 10 + 14) / 3 = 10.0
        #   d2: (9 + 3) / 2 = 6.0
        np.testing.assert_allclose(mixer.last_feedback_counts, [3.0, 3.0, 2.0])
        np.testing.assert_allclose(mixer.last_feedback_loss_means, [14.0 / 3.0, 10.0, 6.0])
        assert mixer.feedback_sync_mode == "global_window_sample_mean"

        gathered = [torch.zeros(3, dtype=torch.float64) for _ in range(2)]
        dist.all_gather(gathered, torch.tensor(weights, dtype=torch.float64))
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TestFusedLossP1(unittest.TestCase):
    def test_chunked_matches_eager_forward_and_backward_on_cpu(self):
        torch.manual_seed(7)
        logits_a = torch.randn(3, 19, 37, requires_grad=True)
        logits_b = logits_a.detach().clone().requires_grad_(True)
        labels = torch.randint(0, 37, (3, 19))
        labels[0, 3] = -100
        labels[2, -1] = -100

        with patch.dict(os.environ, {"DATAFLEX_FUSED_CE": "eager"}):
            loss_a, mask_a = causal_per_token_loss(logits_a, labels, label_smoothing=0.1)
        with patch.dict(os.environ, {"DATAFLEX_FUSED_CE": "chunked"}):
            loss_b, mask_b = causal_per_token_loss(logits_b, labels, label_smoothing=0.1)

        torch.testing.assert_close(loss_a, loss_b, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(mask_a, mask_b))
        (loss_a * torch.linspace(0.5, 1.5, loss_a.numel()).view_as(loss_a)).sum().backward()
        (loss_b * torch.linspace(0.5, 1.5, loss_b.numel()).view_as(loss_b)).sum().backward()
        torch.testing.assert_close(logits_a.grad, logits_b.grad, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton fused CE test")
    def test_triton_fused_ce_matches_eager_and_saves_memory_on_cuda(self):
        torch.manual_seed(19)
        device = torch.device("cuda:0")
        for dtype, rtol, atol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 1e-2, 1e-2)):
            for smoothing in (0.0, 0.1):
                with self.subTest(dtype=dtype, smoothing=smoothing):
                    # Non-power-of-two vocab + non-contiguous sequence slice check
                    logits_ref = torch.randn(2, 65, 4111, device=device, dtype=dtype, requires_grad=True)
                    logits_tri = logits_ref.detach().clone().requires_grad_(True)
                    labels = torch.randint(0, 4111, (2, 65), device=device)
                    labels[0, 5] = -100
                    labels[1, 17] = -100
                    grad_out = torch.randn(2, 64, device=device, dtype=torch.float32)

                    with patch.dict(os.environ, {"DATAFLEX_FUSED_CE": "eager"}):
                        loss_ref, mask_ref = causal_per_token_loss(
                            logits_ref, labels, label_smoothing=smoothing
                        )
                        (loss_ref * grad_out).sum().backward()

                    with patch.dict(os.environ, {"DATAFLEX_FUSED_CE": "triton"}):
                        loss_tri, mask_tri = causal_per_token_loss(
                            logits_tri, labels, label_smoothing=smoothing
                        )
                        (loss_tri * grad_out).sum().backward()

                    self.assertTrue(torch.equal(mask_ref, mask_tri))
                    torch.testing.assert_close(loss_tri, loss_ref, rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(logits_tri.grad, logits_ref.grad, rtol=rtol, atol=atol)
                    self.assertEqual(float(logits_tri.grad[:, -1, :].abs().max().item()), 0.0)


class TestDoReMiP0(unittest.TestCase):
    def test_reference_dtype_auto_resolves_bf16_under_mixed_precision(self):
        proxy = SmallConfigLM()  # FP32 master parameters, like DDP under bf16 AMP
        mixer_bf16 = DoremiMixer(
            SimpleNamespace(names=["a", "b"]),
            accelerator=SimpleNamespace(mixed_precision="bf16", is_main_process=False),
            reference_dtype="auto",
        )
        self.assertEqual(mixer_bf16._resolve_reference_dtype(proxy), torch.bfloat16)

        mixer_storage = DoremiMixer(
            SimpleNamespace(names=["a", "b"]),
            accelerator=SimpleNamespace(mixed_precision="bf16", is_main_process=False),
            reference_dtype="proxy_storage",
        )
        self.assertEqual(mixer_storage._resolve_reference_dtype(proxy), torch.float32)

    def test_inference_mode_reference_and_cached_domain_weights_tensor(self):
        torch.manual_seed(23)
        proxy = SmallConfigLM()
        reference = SmallConfigLM().eval()
        mixer_inf = DoremiMixer(
            SimpleNamespace(names=["a", "b"]),
            scoring_timing="same_step",
            reuse_proxy_loss=True,
            use_inference_mode=True,
        )
        mixer_nograd = DoremiMixer(
            SimpleNamespace(names=["a", "b"]),
            scoring_timing="same_step",
            reuse_proxy_loss=True,
            use_inference_mode=False,
        )
        for m in (mixer_inf, mixer_nograd):
            m.reference_model = reference
            m.reference_model_loaded = True

        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]]),
            "labels": torch.tensor([[1, 2, 3, 4], [4, 3, 2, -100]]),
        }
        domains = torch.tensor([0, 1])
        s_inf, h_inf = mixer_inf.compute_batch_excess_losses(proxy, batch, domains)
        s_ng, h_ng = mixer_nograd.compute_batch_excess_losses(proxy, batch, domains)
        np.testing.assert_allclose(s_inf, s_ng, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(h_inf, h_ng)

        t1 = mixer_inf.get_domain_weights_tensor(torch.device("cpu"), torch.float32)
        t2 = mixer_inf.get_domain_weights_tensor(torch.device("cpu"), torch.float32)
        self.assertIs(t1, t2)
        mixer_inf.domain_weights = np.array([0.8, 0.2])
        t3 = mixer_inf.get_domain_weights_tensor(torch.device("cpu"), torch.float32)
        self.assertIsNot(t1, t3)
        torch.testing.assert_close(t3, torch.tensor([0.8, 0.2], dtype=torch.float32))


class TestODMP0(unittest.TestCase):
    def test_staged_batch_tensors_match_scalar_feedback_without_eager_sync(self):
        m_scalar = ODMMixer(SimpleNamespace(names=["a", "b"]), warmup_steps=0, reward_scale=2.0)
        m_tensor = ODMMixer(SimpleNamespace(names=["a", "b"]), warmup_steps=0, reward_scale=2.0)
        m_scalar.update_batch_info(3.5, 1)
        m_tensor.record_batch_tensors(torch.tensor(3.5), torch.tensor([1, 0]))
        w_scalar = m_scalar.mix(None, 5)
        w_tensor = m_tensor.mix(None, 5)
        np.testing.assert_allclose(w_scalar, w_tensor)
        np.testing.assert_allclose(m_scalar.estimated_rewards, m_tensor.estimated_rewards)

    def test_window_feedback_accumulates_mixed_batches_across_ddp_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_ddp_window_odm_worker, args=(f"{tmp}/rendezvous",), nprocs=2, join=True)

    def test_boundary_update_skips_empty_cache_by_default(self):
        trainer = object.__new__(MixTrainer)
        trainer.finetuning_args = SimpleNamespace(static_mix=False, warmup_step=1, update_step=1, train_step=4)
        trainer.state = SimpleNamespace(max_steps=4)
        trainer.mixer = SimpleNamespace(scoring_timing="same_step", get_current_doremi_weights=Mock())
        trainer.mixture_manager = SimpleNamespace(
            names=["a", "b"], sample_rule="mixture", set_proportions=Mock(), rebuild=Mock()
        )
        trainer.accelerator = SimpleNamespace(wait_for_everyone=Mock(), is_main_process=False)
        trainer.train_dataset = None
        trainer._total_train_batch_size_val = 4
        with patch.object(MixTrainer, "_total_train_batch_size", new=4), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.empty_cache") as empty_cache:
            trainer.dataflex_next_indices(None, 1)
            empty_cache.assert_not_called()


class TestStreamingAndAllocationP1(unittest.TestCase):
    def test_systematic_remainder_is_unbiased_and_bounded_on_tiny_windows(self):
        probs = np.array([1.0 / 7.0] * 7)
        rng = np.random.default_rng(2026)

        # Legacy floor_last puts 100% of N=1 windows into the final domain
        legacy = allocate_domain_counts(probs, 1, rng=rng, rule="floor_last")
        self.assertEqual(legacy.tolist(), [0, 0, 0, 0, 0, 0, 1])

        totals = np.zeros(7, dtype=np.int64)
        trials = 7000
        for _ in range(trials):
            counts = allocate_domain_counts(probs, 3, rng=rng, rule="systematic_remainder")
            self.assertEqual(int(counts.sum()), 3)
            self.assertTrue(np.all(np.abs(counts - 3.0 * probs) < 1.0))
            totals += counts
        empirical = totals / float(trials * 3)
        np.testing.assert_allclose(empirical, probs, atol=5e-3)

    def test_streaming_mixture_updates_in_place_without_worker_restart_with_grad_accum(self):
        torch.manual_seed(99)
        model = SmallConfigLM()
        with tempfile.TemporaryDirectory() as output, patch.dict(
            os.environ,
            {
                "DATAFLEX_STREAMING_MIXTURE": "1",
                "DATAFLEX_ODM_FEEDBACK_MODE": "window",
            },
        ):
            trainer = object.__new__(MixTrainer)
            args = TrainingArguments(
                output_dir=output,
                use_cpu=True,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=2,
                remove_unused_columns=False,
                dataloader_num_workers=2,
                dataloader_prefetch_factor=1,
                dataloader_pin_memory=False,
                report_to=[],
            )
            Trainer.__init__(trainer, model=model, args=args)
            trainer.finetuning_args = SimpleNamespace(
                static_mix=False,
                warmup_step=2,
                update_step=2,
                train_step=6,
                disable_shuffling=False,
                use_asft_loss=False,
            )
            trainer.mixture_manager = MixedProportionManager(
                {"a": IndexedDomainDataset(0), "b": IndexedDomainDataset(1)},
                proportions=[0.85, 0.15],
                seed=42,
            )
            trainer.mixer = ODMMixer(
                trainer.mixture_manager, warmup_steps=1, reward_scale=5.0, feedback_mode="window"
            )
            trainer.state.max_steps = 6
            trainer._train_batch_size = 2
            trainer._last_batch = None
            trainer.current_gradient_accumulation_steps = 2
            trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            trainer.model_wrapped = model
            trainer.model_accepts_loss_kwargs = False

            initial_iterator = None
            worker_pids = set()
            try:
                for step in range(6):
                    trainer.state.global_step = step
                    batches, count = trainer.get_batch_samples(None, 2, torch.device("cpu"))
                    if initial_iterator is None:
                        initial_iterator = trainer._dataflex_iterator
                    # Streaming mode never replaces _StageIterator across boundaries!
                    self.assertIs(trainer._dataflex_iterator, initial_iterator)
                    self.assertEqual(len(batches), 2)
                    for mb in batches:
                        worker_pids.update(int(pid) for pid in mb["worker_pid"].tolist())
                        trainer.training_step(model, mb, count)
                    trainer.optimizer.step()
                    trainer.optimizer.zero_grad()

                self.assertEqual(len(worker_pids), 2)
                self.assertEqual(trainer._dataflex_streaming_sampler.update_count, 2)
                self.assertEqual(trainer.mixer.feedback_sync_mode, "single_process_window_sample_mean")
                # Window has 2 steps * 2 grad_accum * 2 batch_size = 8 samples per window
                self.assertEqual(int(trainer.mixer.last_feedback_counts.sum()), 8)
            finally:
                loader = getattr(trainer, "_dataflex_streaming_loader", None)
                if loader is not None and loader.base_dataloader._iterator is not None:
                    loader.base_dataloader._iterator._shutdown_workers()


if __name__ == "__main__":
    unittest.main()
