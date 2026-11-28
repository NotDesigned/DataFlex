"""Run with torchrun --standalone --nproc_per_node=2 (CPU/Gloo DDP)."""
import numpy as np
import torch
import torch.distributed as dist

from test_odm_forward_prefetch import run_training


def main():
    torch.set_num_threads(1)
    for window in (1, 3):
        control = run_training(False, window)
        early = run_training(True, window)
        assert control["samples"] == early["samples"]
        assert control["losses"] == early["losses"]
        assert control["builds"] == early["builds"]
        assert control["syncs"] == early["syncs"]
        for a, b in zip(control["parameters"], early["parameters"]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(control["rng"], early["rng"], rtol=0, atol=0)
        np.testing.assert_array_equal(control["policy"], early["policy"])
        np.testing.assert_array_equal(control["rewards"], early["rewards"])
        policy = torch.tensor(early["policy"])
        all_policies = [torch.empty_like(policy) for _ in range(dist.get_world_size())]
        dist.all_gather(all_policies, policy)
        for other in all_policies:
            torch.testing.assert_close(policy, other, rtol=0, atol=0)
    if dist.get_rank() == 0:
        print("PASS: 2-rank DDP, identical samples/loss/parameters/RNG/policy; no duplicate policy updates", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
