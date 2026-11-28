"""CPU-worker overlap preserves same-step DoReMi training and plan boundaries."""
import copy
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from dataflex.train.dataset.mixed_proportion_manager import MixedProportionManager
from dataflex.train.trainer.mix_trainer import MixTrainer
from test_doremi_loss_reuse import TinyLM, make_mixer


class TokenSource(Dataset):
    def __init__(self, domain):
        self.domain = domain

    def __len__(self):
        return 32

    def __getitem__(self, row):
        ids = torch.tensor([(row + self.domain + i) % 7 for i in range(5)])
        return {"input_ids": ids, "labels": ids.clone()}


def run_training(early, window):
    torch.manual_seed(123)
    model, reference = TinyLM(), TinyLM()
    with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, {
        "DATAFLEX_DOREMI_FORWARD_PREFETCH": str(int(early)),
        "DATAFLEX_ODM_FORWARD_PREFETCH": "0", "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
        "DATAFLEX_DOREMI_PLAN_STEPS": str(window),
    }):
        trainer = object.__new__(MixTrainer)
        args = TrainingArguments(output_dir=output, use_cpu=True,
            per_device_train_batch_size=2, gradient_accumulation_steps=1,
            remove_unused_columns=False,
            ddp_find_unused_parameters=False,
            dataloader_num_workers=2, dataloader_pin_memory=False, report_to=[],
            accelerator_config={"use_seedable_sampler": True})
        Trainer.__init__(trainer, model=model, args=args)
        trainer.finetuning_args = SimpleNamespace(static_mix=False, warmup_step=0,
            update_step=1, train_step=10, disable_shuffling=False, use_asft_loss=False)
        trainer.mixture_manager = MixedProportionManager(
            {"a": TokenSource(0), "b": TokenSource(1)}, proportions=[0.5, 0.5], seed=42)
        trainer.mixer = make_mixer(reference, reuse=True)
        trainer.mixer.mixture_manager = trainer.mixture_manager
        trainer.state.max_steps = 10
        trainer._train_batch_size = 2
        trainer._last_batch = trainer._last_doremi_loss_update = None
        trainer.current_gradient_accumulation_steps = 1
        trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        if trainer.accelerator.num_processes > 1:
            model = trainer.accelerator.prepare(model)
        trainer.model_wrapped = model
        trainer.model_accepts_loss_kwargs = False
        samples, losses, boundaries = [], [], []
        try:
            for step in range(10):
                trainer.state.global_step = step
                batches, count = trainer.get_batch_samples(None, 1, torch.device('cpu'))
                batch = batches[0]
                samples.append((batch['input_ids'].tolist(), batch['domain_id'].tolist()))
                handle = trainer.model.head.weight.register_hook(
                    lambda grad: (boundaries.append(getattr(trainer, '_doremi_prefetched_boundary', None)), grad)[1])
                loss = trainer.training_step(model, batch, count)
                handle.remove()
                losses.append(float(loss))
                trainer.optimizer.step()
                trainer.optimizer.zero_grad()
            return {'samples': samples, 'losses': losses,
                'parameters': [p.detach().clone() for p in model.parameters()],
                'rng': torch.get_rng_state(), 'weights': copy.deepcopy(trainer.mixer.weight_history),
                'builds': trainer._dataflex_plan_build_count,
                'prefetches': getattr(trainer, '_doremi_forward_prefetch_count', 0),
                'boundaries': boundaries, 'reuse_count': trainer.mixer.proxy_loss_reuse_count,
                'reference_calls': reference.forward_calls, 'proxy_calls': trainer.model.forward_calls}
        finally:
            loader = getattr(trainer, '_dataflex_reusable_loader', None)
            if loader is not None and loader.base_dataloader._iterator is not None:
                loader.base_dataloader._iterator._shutdown_workers()


class DoReMiForwardPrefetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_real_training_preserves_samples_losses_parameters_rng_and_weights(self):
        for window in (1, 3, 'full'):
            with self.subTest(window=window):
                late, early = run_training(False, window), run_training(True, window)
                self.assertEqual(late['samples'], early['samples'])
                self.assertEqual(late['losses'], early['losses'])
                for a, b in zip(late['parameters'], early['parameters']):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(late['rng'], early['rng'], rtol=0, atol=0)
                np.testing.assert_array_equal(late['weights'], early['weights'])
                expected = [] if window == 'full' else list(range(window, 10, window))
                self.assertEqual([x for x in early['boundaries'] if x is not None], expected)
                self.assertEqual(early['prefetches'], len(expected))
                self.assertEqual(late['builds'], early['builds'])
                self.assertEqual(early['builds'], 1 + len(expected))
                self.assertEqual(early['reference_calls'], 10)
                self.assertEqual(early['proxy_calls'], 10)
                self.assertEqual(early['reuse_count'], 10)


if __name__ == '__main__':
    unittest.main()
