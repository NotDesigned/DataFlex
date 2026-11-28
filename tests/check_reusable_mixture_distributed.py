"""Run with torchrun --standalone --nproc_per_node=2 for CPU/Gloo sharding."""

from types import SimpleNamespace

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from torch.utils.data import DataLoader, RandomSampler

from dataflex.train.data.reusable_mixture import reusable_mixture_dataloader
from dataflex.train.dataset.mixed_proportion_manager import _MixedSnapshot


class Source:
    def __init__(self, domain):
        self.domain = domain

    def __len__(self):
        return 8

    def __getitem__(self, row):
        return {"value": self.domain * 100 + row}


def main():
    accelerator = Accelerator(cpu=True, dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=42))
    # Deliberately different local RNG streams must not change sample sharding.
    torch.manual_seed(41 + accelerator.process_index)
    sources = {"a": Source(0), "b": Source(1)}
    trainer = SimpleNamespace(
        train_dataset=_MixedSnapshot(list(sources), sources, [(0, i) for i in range(8)]),
        accelerator=accelerator, mixer=None, _train_batch_size=1,
        data_collator=None,
        args=SimpleNamespace(dataloader_num_workers=2, dataloader_pin_memory=False,
                             dataloader_drop_last=False, dataloader_prefetch_factor=2,
                             process_index=accelerator.process_index, seed=42, data_seed=42),
        _get_train_sampler=lambda snapshot: RandomSampler(snapshot),
        _get_collator_with_removed_columns=lambda collator, **kwargs: collator,
    )
    loader = reusable_mixture_dataloader(trainer)
    try:
        original = accelerator.prepare(DataLoader(trainer.train_dataset,
                                                  sampler=RandomSampler(trainer.train_dataset), batch_size=1))
        expected = torch.cat([batch["value"] for batch in original]).to(accelerator.device)
        first = torch.cat([batch["value"] for batch in loader]).to(accelerator.device)
        torch.testing.assert_close(first, expected)
        gathered = accelerator.gather(first)
        assert sorted(gathered.tolist()) == list(range(8)), gathered
        trainer.train_dataset = _MixedSnapshot(list(sources), sources, [(1, i % 8) for i in range(12)])
        original = accelerator.prepare(DataLoader(trainer.train_dataset,
                                                  sampler=RandomSampler(trainer.train_dataset), batch_size=1))
        expected = torch.cat([batch["value"] for batch in original]).to(accelerator.device)
        updated = reusable_mixture_dataloader(trainer)
        assert updated is loader
        second = torch.cat([batch["value"] for batch in updated]).to(accelerator.device)
        torch.testing.assert_close(second, expected)
        gathered = accelerator.gather(second)
        assert sorted(gathered.tolist()) == sorted(100 + i % 8 for i in range(12)), gathered
        assert loader.total_dataset_length == 12
        accelerator.print("PASS: 2 ranks, changed plan length, same random order as rebuilt Accelerate loader")
    finally:
        base_iterator = getattr(getattr(loader, "base_dataloader", loader), "_iterator", None)
        if base_iterator is not None:
            base_iterator._shutdown_workers()
    accelerator.end_training()


if __name__ == "__main__":
    main()
