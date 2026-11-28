"""Unbounded O(K)-memory streaming domain-mixture sampler and DataLoader.

Replaces finite ``B * U`` snapshot index-table reconstruction and iterator
resets with a single run-long DataLoader iterator:
  - Workers hold immutable per-domain source datasets for the entire training run.
  - ``StreamingMixtureSampler`` executes in the parent process in deterministic
    lockstep across DDP ranks, drawing one global batch of ``(domain_id, row_id)``
    keys at a time via unbiased systematic-remainder quota allocation.
  - Updating domain proportions mutates only the K-element probability vector in
    O(K) time without resetting ``iter(dataloader)`` or discarding worker queues.
  - Compatible with any ``gradient_accumulation_steps >= 1``, DDP, DeepSpeed, or FSDP.
"""

from __future__ import annotations

import functools
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers.trainer_utils import seed_worker

from dataflex.train.dataset.mixed_proportion_manager import allocate_domain_counts


class StreamingMixtureSources(Dataset):
    """Immutable per-domain source container indexed by ``(domain_id, row_id)``."""

    def __init__(self, manager, total_samples: int):
        self.names = tuple(manager.names)
        self.sources = manager.sources
        self.total_samples = int(total_samples)

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, key):
        domain, row = key
        item = self.sources[self.names[int(domain)]][int(row)]
        return {**item, "domain_id": int(domain)}


class StreamingMixtureSampler(Sampler):
    """Deterministic lockstep streaming sampler yielding ``(domain_id, row_id)`` keys.

    Because PyTorch's ``_MultiProcessingDataLoaderIter._try_put_index`` advances
    ``sampler_iter`` strictly synchronously on the main thread (``prefetch_factor
    * num_workers`` times at startup, then once per ``next()``), every DDP rank
    consumes identical chunks when seeded identically and updated at synchronized
    step boundaries. Accelerate's ``BatchSamplerShard`` then slices each global
    microbatch disjointly across ranks.
    """

    def __init__(
        self,
        *,
        names: list[str],
        sizes: list[int],
        probs: np.ndarray,
        total_samples: int,
        chunk_size: int,
        seed: int = 42,
        allocation_rule: str = "systematic_remainder",
    ):
        self.names = tuple(names)
        self.sizes = np.asarray(sizes, dtype=np.int64)
        self.k = len(self.names)
        self.total_samples = max(1, int(total_samples))
        self.chunk_size = max(1, int(chunk_size))
        self.seed = int(seed)
        self.allocation_rule = allocation_rule
        self._epoch = 0
        self.update_count = 0
        self.probs = self._normalize(probs)

    @staticmethod
    def _normalize(probs) -> np.ndarray:
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0 or (not np.all(np.isfinite(arr))) or arr.sum() <= 0:
            raise ValueError(f"invalid streaming mixture probabilities: {probs}")
        return arr / arr.sum()

    def update_proportions(self, probs) -> None:
        self.probs = self._normalize(probs)
        self.update_count += 1

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.total_samples

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch * 1_000_003)
        emitted = 0
        while emitted < self.total_samples:
            take_total = min(self.chunk_size, self.total_samples - emitted)
            counts = allocate_domain_counts(
                self.probs, take_total, rng=rng, rule=self.allocation_rule
            )
            keys: list[tuple[int, int]] = []
            for domain_id, take in enumerate(counts.tolist()):
                if take <= 0:
                    continue
                cap = int(self.sizes[domain_id])
                rows = rng.choice(cap, size=take, replace=True).tolist()
                keys.extend((domain_id, r) for r in rows)
            if len(keys) > 1:
                perm = rng.permutation(len(keys)).tolist()
                keys = [keys[i] for i in perm]
            for key in keys:
                yield key
            emitted += len(keys)


def streaming_mixture_dataloader(trainer):
    """Build or return the single run-long streaming DataLoader for ``MixTrainer``."""
    existing = getattr(trainer, "_dataflex_streaming_loader", None)
    if existing is not None:
        return existing

    manager = trainer.mixture_manager
    if manager is None:
        raise ValueError("streaming mixture loading requires a MixedProportionManager")

    budget = trainer.dataflex_step_budget()
    if budget is None or budget <= 0:
        budget = max(1, int(getattr(trainer.state, "max_steps", 0)) or trainer._steps_for_one_pass())

    grad_accum = max(1, int(getattr(trainer.args, "gradient_accumulation_steps", 1)))
    world_size = max(1, int(getattr(trainer.accelerator, "num_processes", 1)))
    global_microbatch = int(trainer._train_batch_size) * world_size
    # Extra slack ensures _StageIterator never needs a mid-run epoch rollover
    # even when drop_last or prefetch lookahead consumes one extra batch.
    total_samples = (int(budget) + 2) * int(trainer._total_train_batch_size)
    chunk_size = max(global_microbatch * grad_accum, global_microbatch)

    seed = getattr(trainer.args, "data_seed", None)
    if seed is None:
        seed = getattr(trainer.args, "seed", 42)
    alloc_rule = manager.allocation_rule
    if alloc_rule == "floor_last":
        # Default streaming mode upgrades small global-microbatch chunks to
        # unbiased systematic remainder so B*accum chunks do not bias domain K-1.
        alloc_rule = "systematic_remainder"

    sources = StreamingMixtureSources(manager, total_samples=total_samples)
    sampler = StreamingMixtureSampler(
        names=manager.names,
        sizes=[manager.sizes[n] for n in manager.names],
        probs=manager._current_probs(),
        total_samples=total_samples,
        chunk_size=chunk_size,
        seed=seed,
        allocation_rule=alloc_rule,
    )

    collator = trainer._get_collator_with_removed_columns(trainer.data_collator, description="training")
    if trainer.mixer is not None:
        trainer.mixer.data_collator = collator

    params = dict(
        batch_size=trainer._train_batch_size,
        sampler=sampler,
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

    # Placeholder dataset attribute for upstream Trainer length/column checks.
    if trainer.train_dataset is None:
        trainer.train_dataset = sources

    loader = trainer.accelerator.prepare(DataLoader(sources, **params))
    trainer._dataflex_streaming_sources = sources
    trainer._dataflex_streaming_sampler = sampler
    trainer._dataflex_streaming_loader = loader
    trainer._dataflex_plan_build_count = getattr(trainer, "_dataflex_plan_build_count", 0) + 1
    return loader
