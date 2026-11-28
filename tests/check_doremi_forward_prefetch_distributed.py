"""Run with torchrun --standalone --nproc_per_node=2; CPU/Gloo."""
import numpy as np
import torch
import torch.distributed as dist
from test_doremi_forward_prefetch import run_training


def main():
    torch.set_num_threads(1)
    for window in (1, 3, 'full'):
        late, early = run_training(False, window), run_training(True, window)
        for key in ('samples', 'losses', 'builds', 'reuse_count', 'reference_calls', 'proxy_calls'):
            assert late[key] == early[key], (window, key)
        for a, b in zip(late['parameters'], early['parameters']):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(late['rng'], early['rng'], rtol=0, atol=0)
        np.testing.assert_array_equal(late['weights'], early['weights'])
        weights = torch.tensor(early['weights'][-1])
        others = [torch.empty_like(weights) for _ in range(dist.get_world_size())]
        dist.all_gather(others, weights)
        for other in others:
            torch.testing.assert_close(weights, other, rtol=0, atol=0)
    if dist.get_rank() == 0:
        print('PASS: DoReMi prefetch, 2 ranks, identical samples/loss/parameters/RNG/policy, no duplicate updates', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
