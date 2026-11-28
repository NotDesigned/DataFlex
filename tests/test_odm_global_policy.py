"""Global ODM feedback uses each rank's LAST batch, not an interval history."""
import json
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dataflex.train.mixer.odm_mixer import ODMMixer


def make_mixer(sync_policy=True, **kwargs):
    return ODMMixer(
        SimpleNamespace(names=["a", "b"]), alpha=0.5, warmup_steps=0,
        reward_scale=1.0, initial_proportions=[0.25, 0.75],
        sync_policy=sync_policy, **kwargs,
    )


def global_policy_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mixer = make_mixer()
        # Different domains and different losses across ranks.  An overwritten
        # old sample must not be included as an interval accumulator would do.
        mixer.update_batch_info(1000.0, 1 - rank)
        mixer.update_batch_info(2.0 if rank == 0 else 8.0, rank)
        weights = mixer.mix(None, 100)
        np.testing.assert_allclose(mixer.last_feedback_loss_means, [2.0, 8.0])
        np.testing.assert_array_equal(mixer.last_feedback_counts, [1.0, 1.0])
        np.testing.assert_allclose(mixer.estimated_rewards, [4.0, 16.0 / 3.0])
        gathered = [torch.zeros(2, dtype=torch.float64) for _ in range(2)]
        dist.all_gather(gathered, torch.tensor(weights))
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        old_rewards = mixer.estimated_rewards.copy()
        old_probability = weights[0]

        # Both ranks now saw the same domain with unequal losses.  Update the
        # domain EMA once using their mean, rather than once per rank.
        mixer.update_batch_info(2.0 if rank == 0 else 6.0, 0)
        weights = mixer.mix(None, 101)
        np.testing.assert_allclose(mixer.last_feedback_loss_means, [4.0, 0.0])
        np.testing.assert_array_equal(mixer.last_feedback_counts, [2.0, 0.0])
        np.testing.assert_allclose(
            mixer.estimated_rewards,
            [0.5 * old_rewards[0] + 0.5 * 4.0 / old_probability, old_rewards[1]],
        )
        dist.all_gather(gathered, torch.tensor(weights))
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        assert mixer.feedback_sync_mode == "global_last_batch_mean"
        assert mixer.policy_sync_count == 2

        # Missing/invalid local feedback must still participate in the tiny
        # collective; neither rank may branch around it and deadlock its peer.
        old_rewards = mixer.estimated_rewards.copy()
        mixer.prev_batch_info = None if rank == 0 else {"loss": float("nan"), "domain_id": 1}
        mixer.mix(None, 102)
        np.testing.assert_allclose(mixer.estimated_rewards, old_rewards)
        np.testing.assert_array_equal(mixer.last_feedback_counts, [0.0, 0.0])
        assert mixer.policy_sync_count == 3

        # Explicit compatibility switch reproduces rank-local reward updates.
        legacy = make_mixer(sync_policy=False)
        legacy.update_batch_info(2.0 if rank == 0 else 8.0, rank)
        local_weights = legacy.mix(None, 100)
        expected_rewards = [4.0, 0.0] if rank == 0 else [0.0, 16.0 / 3.0]
        np.testing.assert_allclose(legacy.estimated_rewards, expected_rewards)
        dist.all_gather(gathered, torch.tensor(local_weights))
        assert not torch.allclose(gathered[0], gathered[1])
        assert legacy.feedback_sync_mode == "local_last_batch"
        assert legacy.policy_sync_count == 0
    finally:
        dist.destroy_process_group()


class ODMGlobalPolicyTests(unittest.TestCase):
    def test_single_process_retains_last_batch_feedback_semantics(self):
        mixer = make_mixer()
        mixer.update_batch_info(1000.0, 1)
        mixer.update_batch_info(5.0, 0)
        mixer.mix(None, 100)
        np.testing.assert_allclose(mixer.estimated_rewards, [10.0, 0.0])
        np.testing.assert_array_equal(mixer.last_feedback_counts, [1.0, 0.0])
        self.assertEqual(mixer.feedback_sync_mode, "single_process_last_batch")

    def test_warmup_does_not_update_rewards_or_synchronize(self):
        mixer = make_mixer()
        mixer.warmup_steps = 20
        mixer.update_batch_info(1000.0, 1)
        np.testing.assert_allclose(mixer.mix(None, 20), [0.25, 0.75])
        np.testing.assert_allclose(mixer.estimated_rewards, [0.0, 0.0])
        self.assertEqual(mixer.policy_sync_count, 0)

    def test_weight_log_records_policy_synchronization_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            mixer = make_mixer(sync_policy=False, output_dir=directory)
            mixer.update_batch_info(3.0, 1)
            mixer.mix(None, 100)
            with open(f"{directory}/odm_weights.jsonl") as stream:
                record = json.loads(stream.readline())
            self.assertFalse(record["sync_policy"])
            self.assertEqual(record["feedback_sync_mode"], "local_last_batch")
            self.assertEqual(record["feedback_counts"], [0.0, 1.0])
            self.assertEqual(record["feedback_loss_means"], [0.0, 3.0])

    def test_two_rank_global_policy_and_legacy_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(global_policy_worker, args=(f"{directory}/rendezvous",), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
