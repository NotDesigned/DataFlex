"""Start CPU worker requests without advancing Accelerate's device iterator."""

from accelerate.data_loader import DataLoaderShard
from accelerate.utils import synchronize_rng_states


class _PrimedLoader:
    """Give DataLoaderShard the already-started raw iterator exactly once.

    Calling iter(DataLoaderShard) alone does nothing: its generator is lazy.
    Starting the raw PyTorch iterator queues worker requests but neither waits
    for a batch nor performs H2D copies or distributed operations in a thread.
    """

    def __init__(self, loader):
        self.loader = loader
        self.pending = None

    def __getattr__(self, name):
        return getattr(self.loader, name)

    @property
    def __class__(self):
        # DataLoaderShard exposes its base loader's class for isinstance checks.
        return self.loader.__class__

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if self.pending is not None:
            iterator, self.pending = self.pending, None
            return iterator
        return iter(self.loader)

    def prime(self):
        if self.pending is not None:
            raise RuntimeError("previous prefetched mixture window was not consumed")
        self.pending = iter(self.loader)


def prime_cpu_workers(loader):
    """Queue the first prefetch_factor * num_workers CPU batches of a new plan."""
    if not isinstance(loader, DataLoaderShard) or loader.use_stateful_dataloader:
        raise ValueError("ODM forward prefetch requires a non-stateful Accelerate DataLoaderShard")
    if loader.num_workers <= 0:
        raise ValueError("ODM forward prefetch requires dataloader_num_workers > 0")
    # Same setup as DataLoaderShard.__iter__, before its raw iterator is made.
    # Repeating synchronization on consumption is harmless; no thread runs it.
    if loader.rng_types is not None:
        synchronize_rng_states(loader.rng_types, loader.synchronized_generator)
    loader.set_epoch(loader.iteration)
    if not isinstance(loader.base_dataloader, _PrimedLoader):
        loader.base_dataloader = _PrimedLoader(loader.base_dataloader)
    loader.base_dataloader.prime()
