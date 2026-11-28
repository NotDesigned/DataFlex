"""CPU checks for DoReMi's opt-in same-step reuse and global domain scores.

Run with: .venv/bin/python -m unittest discover -s tests -p 'test_doremi_loss_reuse.py'
"""
import copy
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dataflex.train.mixer.doremi_mixer import DoremiMixer
from dataflex.train.trainer.mix_trainer import MixTrainer


class TinyLM(torch.nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.embedding = torch.nn.Embedding(7, 4)
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(4, 7)
        self.config = SimpleNamespace(attention_dropout=dropout)
        self.forward_calls = 0
        self.scalar_loss_requests = 0
        self.cache_requests = 0

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=True, use_cache=False):
        self.forward_calls += 1
        self.scalar_loss_requests += int(labels is not None)
        self.cache_requests += int(use_cache)
        logits = self.head(self.dropout(self.embedding(input_ids)))
        return SimpleNamespace(logits=logits)


def make_mixer(reference, reuse=False, timing="same_step"):
    mixer = DoremiMixer(
        SimpleNamespace(names=["a", "b"]), scoring_timing=timing,
        reuse_proxy_loss=reuse, reweight_eta=0.5,
    )
    mixer.reference_model = reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    mixer.reference_model_loaded = True
    return mixer


def make_trainer(mixer):
    trainer = object.__new__(MixTrainer)
    trainer.mixer = mixer
    trainer.finetuning_args = SimpleNamespace(static_mix=False, warmup_step=0, update_step=1)
    trainer.state = SimpleNamespace(global_step=0)
    trainer.label_smoother = None
    trainer.accelerator = SimpleNamespace(is_main_process=False)
    trainer._last_doremi_loss_update = None
    return trainer


def example_batch():
    return {
        "input_ids": torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 2, 0]]),
        "attention_mask": torch.ones((3, 4), dtype=torch.long),
        "labels": torch.tensor([[0, 1, 2, 3], [3, 2, 1, -100], [1, 3, -100, -100]]),
        "domain_id": torch.tensor([0, 1, 1]),
    }


def distributed_score_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        model = TinyLM()
        mixer = DoremiMixer(SimpleNamespace(names=["a", "b"]))
        mixer.reference_model_loaded = True
        # Domain a appears on both ranks with unequal valid-token counts.  The
        # correct score is (2 + 4 + 6)/3=4, not the mean of rank means (3+6)/2.
        losses = torch.tensor([[2.0, 4.0], [10.0, 12.0]]) if rank == 0 else torch.tensor([[6.0, 0.0]])
        valid = torch.tensor([[True, True], [True, True]]) if rank == 0 else torch.tensor([[True, False]])
        domains = torch.tensor([0, 1]) if rank == 0 else torch.tensor([0])
        mixer._compute_per_token_loss = lambda *_: (losses, valid)
        batch = {"input_ids": torch.zeros((len(domains), 3), dtype=torch.long)}
        scores, has = mixer.compute_batch_excess_losses(model, batch, domains)
        np.testing.assert_allclose(scores, [4.0, 11.0])
        np.testing.assert_array_equal(has, [True, True])
    finally:
        dist.destroy_process_group()


class DoremiReuseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_default_labels_are_reweighted_without_mutating_batch(self):
        model = TinyLM()
        mixer = make_mixer(TinyLM(), timing="boundary")
        mixer.domain_weights = np.array([0.2, 0.8])
        trainer = make_trainer(mixer)
        batch = example_batch()
        original_labels = batch["labels"].clone()
        loss = trainer.compute_loss(model, batch)
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"]).logits
            tokens, valid = mixer.per_token_loss_from_logits(logits, batch["labels"])
            sample_loss = tokens.sum(1) / valid.sum(1)
            expected = (sample_loss * torch.tensor([0.2, 0.8, 0.8])).mean()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(batch["labels"], original_labels)
        self.assertIn("domain_id", batch)
        self.assertEqual(model.scalar_loss_requests, 0)
        loss.backward()
        self.assertIsNotNone(model.head.weight.grad)

    def test_same_step_reuse_matches_recompute_loss_gradients_and_trajectory(self):
        proxy = TinyLM()
        reference = TinyLM()
        proxies = [copy.deepcopy(proxy), copy.deepcopy(proxy)]
        mixers = [make_mixer(copy.deepcopy(reference), reuse=reuse) for reuse in (False, True)]
        trainers = [make_trainer(mixer) for mixer in mixers]
        optimizers = [torch.optim.SGD(model.parameters(), lr=0.01) for model in proxies]
        batch = example_batch()
        for step in range(3):
            losses = []
            for model, trainer, optimizer in zip(proxies, trainers, optimizers):
                optimizer.zero_grad()
                trainer.state.global_step = step
                loss = trainer.compute_loss(model, batch)
                loss.backward()
                losses.append(loss.detach())
            torch.testing.assert_close(losses[0], losses[1])
            np.testing.assert_allclose(mixers[0].domain_weights, mixers[1].domain_weights)
            for p0, p1 in zip(proxies[0].parameters(), proxies[1].parameters()):
                torch.testing.assert_close(p0.grad, p1.grad)
            for optimizer in optimizers:
                optimizer.step()
        self.assertEqual(proxies[0].forward_calls, 6)
        self.assertEqual(proxies[1].forward_calls, 3)
        self.assertEqual(mixers[1].proxy_loss_reuse_count, 3)
        for mixer in mixers:
            self.assertEqual(mixer.reference_model.forward_calls, 3)
            self.assertEqual(mixer.reference_model.scalar_loss_requests, 0)
            self.assertEqual(mixer.reference_model.cache_requests, 0)
        for p0, p1 in zip(proxies[0].parameters(), proxies[1].parameters()):
            torch.testing.assert_close(p0, p1)

    def test_dropout_falls_back_to_eval_proxy_forward(self):
        model = TinyLM(dropout=0.2)
        mixer = make_mixer(TinyLM(), reuse=True)
        make_trainer(mixer).compute_loss(model, example_batch())
        self.assertEqual(model.forward_calls, 2)
        self.assertEqual(mixer.proxy_loss_reuse_count, 0)
        self.assertTrue(model.training)

    def test_update_once_per_optimizer_step_with_accumulation(self):
        model = TinyLM()
        mixer = make_mixer(TinyLM(), reuse=True)
        trainer = make_trainer(mixer)
        for _ in range(2):
            trainer.compute_loss(model, example_batch()).backward()
        self.assertEqual(len(mixer.weight_history), 1)
        self.assertEqual(mixer.reference_model.forward_calls, 1)
        trainer.state.global_step = 1
        trainer.compute_loss(model, example_batch())
        self.assertEqual(len(mixer.weight_history), 2)

    def test_boundary_cannot_consume_preupdate_training_loss(self):
        with self.assertRaisesRegex(ValueError, "same_step"):
            DoremiMixer(SimpleNamespace(names=["a", "b"]), reuse_proxy_loss=True)

    def test_distributed_scores_use_global_token_weighted_means(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(distributed_score_worker, args=(f"{directory}/rendezvous",), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
