"""Fresh ODM feedback launches CPU work before backward; no extra policy lag."""
import multiprocessing
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer, TrainingArguments

from dataflex.train.data.forward_prefetch import prime_cpu_workers
from dataflex.train.dataset.mixed_proportion_manager import MixedProportionManager
from dataflex.train.mixer.odm_mixer import ODMMixer
from dataflex.train.trainer.mix_trainer import MixTrainer


class Source(Dataset):
    def __init__(self, domain, event=None):
        self.domain, self.event = domain, event

    def __len__(self):
        return 32

    def __getitem__(self, row):
        if self.event is not None:
            self.event.set()
        return {"input_ids": torch.tensor([float(row + self.domain * 32) / 64]),
                "labels": torch.tensor([float(self.domain)])}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, input_ids, labels, domain_id=None):
        return {"loss": (self.linear(self.dropout(input_ids)) - labels).square().mean()}


def run_training(early, window):
    torch.manual_seed(123)
    model = TinyModel()
    with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, {
        "DATAFLEX_ODM_FORWARD_PREFETCH": str(int(early)),
        "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
    }):
        trainer = object.__new__(MixTrainer)
        args = TrainingArguments(
            output_dir=output, use_cpu=True, per_device_train_batch_size=4,
            gradient_accumulation_steps=1, dataloader_num_workers=2,
            dataloader_pin_memory=False, report_to=[],
            accelerator_config={"use_seedable_sampler": True},
        )
        Trainer.__init__(trainer, model=model, args=args)
        trainer.finetuning_args = SimpleNamespace(
            static_mix=False, warmup_step=2, update_step=window, train_step=10,
            disable_shuffling=False, use_asft_loss=False,
        )
        trainer.mixture_manager = MixedProportionManager(
            {"a": Source(0), "b": Source(1)}, proportions=[0.5, 0.5], seed=42,
        )
        trainer.mixer = ODMMixer(trainer.mixture_manager, warmup_steps=2, reward_scale=1.0)
        trainer.state.max_steps = 10
        trainer._train_batch_size = 4
        trainer._last_batch = None
        trainer.current_gradient_accumulation_steps = 1
        trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        if trainer.accelerator.num_processes > 1:
            model = trainer.accelerator.prepare(model)
        trainer.model_wrapped = model
        trainer.model_accepts_loss_kwargs = False
        samples, losses, policies, early_counts = [], [], [], []
        try:
            for step in range(10):
                trainer.state.global_step = step
                batches, count = trainer.get_batch_samples(None, 1, torch.device("cpu"))
                inputs = batches[0]
                samples.append((inputs["input_ids"].tolist(), inputs["domain_id"].tolist()))
                # Hook observes state at the very start of the real backward.
                seen = []
                handle = trainer.model.linear.weight.register_hook(
                    lambda grad: (seen.append(getattr(trainer, "_odm_prefetched_boundary", None)), grad)[1]
                )
                loss = trainer.training_step(model, inputs, count)
                handle.remove()
                early_counts.extend(seen)
                losses.append(float(loss))
                trainer.optimizer.step()
                trainer.optimizer.zero_grad()
                policies.append(trainer.mixer.domain_weights.copy())
            return {
                "samples": samples, "losses": losses,
                "parameters": [p.detach().clone() for p in model.parameters()],
                "policy": trainer.mixer.domain_weights.copy(),
                "rewards": trainer.mixer.estimated_rewards.copy(),
                "builds": trainer._dataflex_plan_build_count,
                "syncs": trainer.mixer.policy_sync_count,
                "prefetch_count": getattr(trainer, "_odm_forward_prefetch_count", 0),
                "before_backward": early_counts,
                "rng": torch.get_rng_state(),
            }
        finally:
            loader = getattr(trainer, "_dataflex_reusable_loader", None)
            if loader is not None and loader.base_dataloader._iterator is not None:
                loader.base_dataloader._iterator._shutdown_workers()


class ODMForwardPrefetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_real_training_preserves_samples_loss_gradients_policy_and_rng(self):
        for window in (1, 3):
            with self.subTest(window=window):
                control = run_training(False, window)
                early = run_training(True, window)
                self.assertEqual(control["samples"], early["samples"])
                self.assertEqual(control["losses"], early["losses"])
                for a, b in zip(control["parameters"], early["parameters"]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(control["rng"], early["rng"], rtol=0, atol=0)
                np.testing.assert_array_equal(control["policy"], early["policy"])
                np.testing.assert_array_equal(control["rewards"], early["rewards"])
                self.assertEqual(control["builds"], early["builds"])
                self.assertEqual(control["syncs"], early["syncs"])
                boundaries = [s for s in range(2, 10) if (s - 2) % window == 0]
                self.assertEqual(early["prefetch_count"], len(boundaries))
                self.assertEqual([s for s in early["before_backward"] if s is not None], boundaries)
                self.assertEqual(control["before_backward"], [None] * 10)
                # No upcoming plan is made on the final training step.
                self.assertIsNone(early["before_backward"][-1])

    def test_workers_execute_before_device_iterator_is_consumed(self):
        event = multiprocessing.Event()
        accelerator = Accelerator(cpu=True, dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True))
        loader = accelerator.prepare(DataLoader(Source(0, event), batch_size=2, num_workers=2,
                                                persistent_workers=True))
        try:
            lazy_iterator = iter(loader)
            self.assertFalse(event.is_set())
            prime_cpu_workers(loader)
            self.assertIsInstance(loader, DataLoader)
            self.assertTrue(event.wait(timeout=10), "CPU workers never started before next(loader)")
            pids = [w.pid for w in loader.base_dataloader._iterator._workers]
            batches = list(lazy_iterator)
            self.assertEqual(len(batches), 16)
            self.assertEqual(pids, [w.pid for w in loader.base_dataloader._iterator._workers])
            self.assertIsNone(loader.base_dataloader.pending)
        finally:
            if loader.base_dataloader._iterator is not None:
                loader.base_dataloader._iterator._shutdown_workers()

    def test_no_workers_is_rejected(self):
        loader = Accelerator(cpu=True).prepare(DataLoader(Source(0), batch_size=2))
        with self.assertRaisesRegex(ValueError, "num_workers"):
            prime_cpu_workers(loader)


if __name__ == "__main__":
    unittest.main()
