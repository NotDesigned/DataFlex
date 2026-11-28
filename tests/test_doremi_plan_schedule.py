"""Keep uniform input-plan lifetime independent of DoReMi's alpha updates."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from dataflex.train.hooks import WHOLE_DATASET
from dataflex.train.trainer.mix_trainer import MixTrainer


def trainer_for_schedule():
    trainer = object.__new__(MixTrainer)
    trainer.finetuning_args = SimpleNamespace(
        static_mix=False, warmup_step=5, update_step=1, train_step=100,
    )
    trainer.state = SimpleNamespace(max_steps=100)
    trainer.mixer = SimpleNamespace(scoring_timing="same_step", get_current_doremi_weights=Mock())
    trainer.mixture_manager = SimpleNamespace(
        names=["a", "b"], sample_rule="mixture", set_proportions=Mock(), rebuild=Mock(),
    )
    trainer.accelerator = SimpleNamespace(wait_for_everyone=Mock(), is_main_process=False)
    trainer.train_dataset = None
    trainer.print_mixture_info = Mock()
    return trainer


class TestDoremiPlanSchedule(unittest.TestCase):
    def test_plan_boundaries_do_not_follow_policy_warmup_or_update_interval(self):
        for window, expected in (("10", list(range(10, 100, 10))), ("50", [50]), ("full", [])):
            with self.subTest(window=window), patch.dict(os.environ, {"DATAFLEX_DOREMI_PLAN_STEPS": window}), \
                    patch.object(MixTrainer, "_total_train_batch_size", new_callable=PropertyMock, return_value=16), \
                    patch("torch.cuda.is_available", return_value=False), \
                    patch("torch.distributed.is_initialized", return_value=False):
                trainer = trainer_for_schedule()
                trainer._ensure_initial_snapshot()
                boundaries = [step for step in range(101)
                              if trainer.dataflex_next_indices(None, step) is WHOLE_DATASET]
                self.assertEqual(boundaries, expected)
                self.assertEqual(trainer._dataflex_plan_build_count, len(expected) + 1)
                self.assertEqual(trainer.finetuning_args.update_step, 1)
                self.assertEqual(trainer.finetuning_args.warmup_step, 5)
                self.assertEqual(trainer.mixture_manager.rebuild.call_args_list[0].kwargs["num_samples"],
                                 16 * (100 if window == "full" else int(window)))

    def test_last_window_is_shortened_without_repeating_the_initial_plan(self):
        with patch.dict(os.environ, {"DATAFLEX_DOREMI_PLAN_STEPS": "30"}), \
                patch.object(MixTrainer, "_total_train_batch_size", new_callable=PropertyMock, return_value=16), \
                patch("torch.cuda.is_available", return_value=False), \
                patch("torch.distributed.is_initialized", return_value=False):
            trainer = trainer_for_schedule()
            trainer._ensure_initial_snapshot()
            for step in range(100):
                trainer.dataflex_next_indices(None, step)
            sizes = [call.kwargs["num_samples"] for call in trainer.mixture_manager.rebuild.call_args_list]
            self.assertEqual(sizes, [480, 480, 480, 160])

    def test_override_rejects_nonuniform_or_boundary_scoring(self):
        with patch.dict(os.environ, {"DATAFLEX_DOREMI_PLAN_STEPS": "10"}):
            trainer = trainer_for_schedule()
            trainer.mixture_manager.sample_rule = "stratified"
            with self.assertRaisesRegex(ValueError, "uniform"):
                trainer._independent_doremi_plan_steps()
            trainer.mixture_manager.sample_rule = "mixture"
            trainer.mixer.scoring_timing = "boundary"
            with self.assertRaisesRegex(ValueError, "same-step"):
                trainer._independent_doremi_plan_steps()


if __name__ == "__main__":
    unittest.main()
