"""Keep workers alive while replacing a finite domain-mixture sampling plan.

Workers hold immutable source datasets. The parent process sends (domain, row)
keys, so an update never depends on mutating a worker's private dataset copy.
Resetting the finite iterator drains/discards prefetch at each plan boundary.
"""

import functools

from accelerate.data_loader import SeedableRandomSampler
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler
from transformers.trainer_utils import seed_worker

from dataflex.utils.logging import logger


class MixtureSources(Dataset):
    def __init__(self, snapshot):
        self.names = tuple(snapshot.names)
        self.sources = snapshot.sources
        self.length = len(snapshot.index_table)

    def __len__(self):
        return self.length

    def __getitem__(self, key):
        domain, row = key
        item = self.sources[self.names[int(domain)]][int(row)]
        return {**item, "domain_id": int(domain)}


class MixturePlanSampler(Sampler):
    """Map the trainer's usual sampler order onto immutable source keys."""

    def __init__(self, snapshot, sampler):
        self.set_plan(snapshot, sampler)

    def set_plan(self, snapshot, sampler):
        self.snapshot = snapshot
        self.sampler = sampler

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        # Hold this plan for the entire iterator, even if the next one is set.
        table = self.snapshot.index_table
        for index in self.sampler:
            yield table[index]

    def set_epoch(self, epoch):
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)


def reusable_mixture_dataloader(trainer):
    """Return a persistent loader, or None to retain the stock sampler protocol.

    With use_seedable_sampler=False, Accelerate discovers and synchronizes the
    RandomSampler's generator itself. Our key-mapping wrapper hides that
    generator, so this configuration must use the trainer's ordinary loader.
    """
    snapshot = trainer.train_dataset
    if not all(hasattr(snapshot, key) for key in ("names", "sources", "index_table")):
        raise TypeError("reusable mixture loading requires a mixture snapshot")
    sampler = trainer._get_train_sampler(snapshot)
    if (
        isinstance(sampler, RandomSampler)
        and getattr(trainer.accelerator, "use_seedable_sampler", None) is False
    ):
        if not getattr(trainer, "_dataflex_sampler_fallback_logged", False):
            logger.info(
                "[Dataflex] Worker reuse disabled: use_seedable_sampler=False "
                "requires Accelerate's original sampler RNG synchronization; "
                "using the regular DataLoader."
            )
            trainer._dataflex_sampler_fallback_logged = True
        return None
    # Accelerate cannot see through our key-mapping sampler to replace a
    # RandomSampler itself. Apply its normal seedable protocol explicitly;
    # otherwise rank-specific RNG consumption could silently produce overlaps.
    if isinstance(sampler, RandomSampler):
        seed = getattr(trainer.args, "data_seed", None)
        if seed is None:
            seed = getattr(trainer.args, "seed", 42)
        sampler = SeedableRandomSampler(
            snapshot, replacement=sampler.replacement,
            num_samples=sampler._num_samples, generator=sampler.generator,
            data_seed=seed,
        )
    existing = getattr(trainer, "_dataflex_reusable_loader", None)
    if existing is not None:
        if trainer._dataflex_mixture_sources.names != tuple(snapshot.names):
            raise ValueError("source domain order changed during training")
        if trainer._dataflex_mixture_sources.sources is not snapshot.sources:
            # Equal names do not prove equal tokenized data.
            raise ValueError("source datasets changed during training")
        trainer._dataflex_mixture_plan.set_plan(snapshot, sampler)
        trainer._dataflex_mixture_sources.length = len(snapshot.index_table)
        # A freshly built loader begins at epoch zero for every new plan.
        # Reuse its workers while preserving that sampling order.
        if hasattr(existing, "set_epoch"):
            existing.set_epoch(0)
        return existing

    sources = MixtureSources(snapshot)
    plan = MixturePlanSampler(snapshot, sampler)
    collator = trainer._get_collator_with_removed_columns(trainer.data_collator, description="training")
    if trainer.mixer is not None:
        trainer.mixer.data_collator = collator
    params = dict(
        batch_size=trainer._train_batch_size,
        sampler=plan,
        collate_fn=collator,
        num_workers=trainer.args.dataloader_num_workers,
        pin_memory=trainer.args.dataloader_pin_memory,
        persistent_workers=trainer.args.dataloader_num_workers > 0,
        drop_last=trainer.args.dataloader_drop_last,
    )
    if trainer.args.dataloader_num_workers > 0:
        params["worker_init_fn"] = functools.partial(
            seed_worker,
            num_workers=trainer.args.dataloader_num_workers,
            rank=trainer.args.process_index,
        )
        params["prefetch_factor"] = trainer.args.dataloader_prefetch_factor
    loader = trainer.accelerator.prepare(DataLoader(sources, **params))
    trainer._dataflex_mixture_sources = sources
    trainer._dataflex_mixture_plan = plan
    trainer._dataflex_reusable_loader = loader
    return loader
