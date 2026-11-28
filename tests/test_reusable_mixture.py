import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.data_loader import SeedableRandomSampler, get_sampler
from torch.utils.data import DataLoader, RandomSampler

from dataflex.train.data.reusable_mixture import MixturePlanSampler, MixtureSources
from dataflex.train.dataset.mixed_proportion_manager import _MixedSnapshot
from dataflex.train.trainer.mix_trainer import MixTrainer


class ToySource:
    def __init__(self, domain):
        self.domain = domain

    def __len__(self):
        return 32

    def __getitem__(self, row):
        return {"value": self.domain * 100 + row, "worker_pid": os.getpid()}


def snapshot(sources, table):
    return SimpleNamespace(names=list(sources), sources=sources, index_table=table)


class FixedOrder:
    def __init__(self, size):
        self.size = size

    def __iter__(self):
        return iter(range(self.size))

    def __len__(self):
        return self.size


class TestReusableMixture(unittest.TestCase):
    def test_unseedable_accelerate_config_falls_back_without_changing_rng_or_samples(self):
        accelerator = Accelerator(
            cpu=True, dataloader_config=DataLoaderConfiguration(use_seedable_sampler=False)
        )
        sources = {"a": ToySource(0), "b": ToySource(1)}
        trainer = object.__new__(MixTrainer)
        trainer.train_dataset = _MixedSnapshot(list(sources), sources, [(0, i) for i in range(16)])
        trainer.mixture_manager = None
        trainer.mixer = None
        trainer.accelerator = accelerator
        trainer._train_batch_size = 1
        trainer.data_collator = None
        trainer.args = SimpleNamespace(
            dataloader_num_workers=0, dataloader_pin_memory=False,
            dataloader_persistent_workers=False, dataloader_drop_last=False,
            dataloader_prefetch_factor=None, process_index=0, seed=42, data_seed=42,
        )
        trainer.finetuning_args = SimpleNamespace(disable_shuffling=False)
        trainer._get_collator_with_removed_columns = lambda collator, **kwargs: collator

        def collect(flag):
            torch.manual_seed(1234)
            with patch.dict(os.environ, {"DATAFLEX_REUSE_MIXTURE_LOADER": flag}):
                loader = trainer.get_train_dataloader()
                values = torch.cat([batch["value"] for batch in loader])
            sampler = get_sampler(loader)
            self.assertIsInstance(sampler, RandomSampler)
            self.assertNotIsInstance(sampler, SeedableRandomSampler)
            self.assertIs(loader.dataset, trainer.train_dataset)
            return values, torch.get_rng_state()

        expected, expected_rng = collect("0")
        with patch("dataflex.train.data.reusable_mixture.logger.info") as log:
            for _ in range(2):
                actual, actual_rng = collect("1")
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual_rng, expected_rng)
            log.assert_called_once()
        self.assertFalse(hasattr(trainer, "_dataflex_reusable_loader"))

    def test_source_keys_preserve_rows_domains_and_order(self):
        sources = {"a": ToySource(0), "b": ToySource(1)}
        first = snapshot(sources, [(1, 4), (0, 2), (1, 4), (0, 9)])
        plan = MixturePlanSampler(first, FixedOrder(4))
        loader = DataLoader(MixtureSources(first), sampler=plan, batch_size=2)
        batches = list(loader)
        self.assertEqual(torch.cat([b["value"] for b in batches]).tolist(), [104, 2, 104, 9])
        self.assertEqual(torch.cat([b["domain_id"] for b in batches]).tolist(), [1, 0, 1, 0])

    def test_workers_survive_and_prefetched_old_keys_are_discarded(self):
        sources = {"a": ToySource(0), "b": ToySource(1)}
        first = snapshot(sources, [(0, i) for i in range(24)])
        plan = MixturePlanSampler(first, FixedOrder(24))
        loader = DataLoader(MixtureSources(first), sampler=plan, batch_size=1,
                            num_workers=2, persistent_workers=True, prefetch_factor=2)
        try:
            old_iterator = iter(loader)
            first_batches = [next(old_iterator), next(old_iterator)]
            worker_pids = {int(b["worker_pid"][0]) for b in first_batches}
            second = snapshot(sources, [(1, i) for i in range(5)])
            plan.set_plan(second, FixedOrder(5))
            new_batches = list(iter(loader))
            self.assertEqual([int(b["value"][0]) for b in new_batches], list(range(100, 105)))
            self.assertEqual({int(b["worker_pid"][0]) for b in new_batches}, worker_pids)
            self.assertEqual(len(loader), 5)
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()


if __name__ == "__main__":
    unittest.main()
