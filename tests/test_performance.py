import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from dataflex.train.hooks import DataflexTrainerMixin, performance_scope
from dataflex.train.performance import SteadyStateTimingCallback, TrainingProfileCallback


class TestSteadyStateTiming(unittest.TestCase):
    def test_excludes_startup_and_times_all_remaining_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"DATAFLEX_BENCHMARK_WARMUP_STEPS": "20", "RANK": "0"}), \
                patch("torch.cuda.is_available", return_value=False), \
                patch("torch.distributed.is_initialized", return_value=False), \
                patch("dataflex.train.performance.time.perf_counter", side_effect=[100.0, 116.0]):
            trainer = SimpleNamespace(
                _total_train_batch_size=16, _dataflex_plan_build_count=10, mixer=None,
                finetuning_args=SimpleNamespace(warmup_step=0, update_step=1),
            )
            callback = SteadyStateTimingCallback(trainer)
            args = SimpleNamespace(process_index=0, output_dir=directory)
            state = SimpleNamespace(global_step=0, max_steps=100)
            callback.on_train_begin(args, state, None)
            for step in range(1, 101):
                state.global_step = step
                callback.on_step_end(args, state, None)
            callback.on_train_end(args, state, None)
            result = json.loads((Path(directory) / "steady_state_timing.json").read_text())
            self.assertEqual(result["measured_optimizer_steps"], 80)
            self.assertEqual(result["max_rank_elapsed_seconds"], 16.0)
            self.assertEqual(result["samples_per_second"], 80.0)
            self.assertEqual(result["sampling_plan_builds"], 10)
            self.assertIn("memory_mib", result)
            self.assertIn("step_latency", result)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU event latency and VRAM tracking")
    def test_cuda_step_latency_and_vram_metrics(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"DATAFLEX_BENCHMARK_WARMUP_STEPS": "2", "RANK": "0"}), \
                patch("torch.distributed.is_initialized", return_value=False):
            sampler = SimpleNamespace(update_count=0)
            trainer = SimpleNamespace(
                _total_train_batch_size=4,
                _dataflex_plan_build_count=1,
                _dataflex_streaming_sampler=sampler,
                mixer=None,
                finetuning_args=SimpleNamespace(warmup_step=0, update_step=2),
            )
            callback = SteadyStateTimingCallback(trainer)
            args = SimpleNamespace(process_index=0, output_dir=directory)
            state = SimpleNamespace(global_step=0, max_steps=6)
            callback.on_train_begin(args, state, None)
            buf = torch.ones((1024, 1024), device="cuda")
            for step in range(1, 7):
                buf = buf * 1.0001
                if step == 4:
                    sampler.update_count += 1
                state.global_step = step
                callback.on_step_end(args, state, None)
            callback.on_train_end(args, state, None)
            result = json.loads((Path(directory) / "steady_state_timing.json").read_text())
            self.assertEqual(result["measured_optimizer_steps"], 4)
            self.assertGreater(result["memory_mib"]["steady_peak_allocated_mib"], 0.0)
            lat = result["step_latency"]
            self.assertEqual(lat["normal_step_count"], 3)
            self.assertEqual(lat["boundary_step_count"], 1)
            self.assertGreater(lat["gpu_p50_ms"], 0.0)
            self.assertIsNotNone(lat["normal_step_p50_ms"])
            self.assertIsNotNone(lat["boundary_step_p50_ms"])


class TestBoundedProfile(unittest.TestCase):
    def test_failed_training_closes_profile_and_preserves_original_error(self):
        profiler = Mock()
        profiler.stop.side_effect = RuntimeError("cleanup failed")

        class FailingTrainerBase:
            def add_callback(self, callback):
                pass

            def train(self):
                self._dataflex_profile_callback.profiler = profiler
                raise ValueError("training failed")

        class Trainer(DataflexTrainerMixin, FailingTrainerBase):
            args = SimpleNamespace(max_steps=10)

        with patch.dict(os.environ, {"DATAFLEX_PROFILE": "1", "DATAFLEX_DEBUG_STACK_SECONDS": ""}):
            trainer = Trainer()
            with self.assertRaisesRegex(ValueError, "training failed"):
                trainer.train()
        profiler.stop.assert_called_once()
        self.assertIsNone(trainer._dataflex_profile_callback.profiler)

    def test_close_releases_profiler_once_even_if_stop_fails(self):
        callback = TrainingProfileCallback()
        profiler = Mock()
        callback.profiler = profiler
        profiler.stop.side_effect = RuntimeError("profile export interrupted")
        with self.assertRaisesRegex(RuntimeError, "profile export interrupted"):
            callback.close()
        self.assertIsNone(callback.profiler)
        callback.close()
        profiler.stop.assert_called_once()

    def test_exports_only_a_short_window_with_named_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "RANK": "0", "DATAFLEX_PROFILE": "1",
                "DATAFLEX_PROFILE_DIR": directory,
                "DATAFLEX_PROFILE_WAIT": "1", "DATAFLEX_PROFILE_WARMUP": "1",
                "DATAFLEX_PROFILE_ACTIVE": "2",
            }
            callback = TrainingProfileCallback()
            args = SimpleNamespace(process_index=0, output_dir=directory)
            with patch.dict(os.environ, environment), patch("torch.cuda.is_available", return_value=False):
                callback.on_train_begin(args, None, None)
                for _ in range(6):
                    with performance_scope("data_wait"):
                        torch.ones(8).sum()
                    callback.on_step_end(args, None, None)
                callback.on_train_end(args, None, None)
            operators = json.loads((Path(directory) / "operators.json").read_text())
            named = [row for row in operators if row["name"] == "dataflex/data_wait"]
            self.assertEqual(named[0]["count"], 2)
            self.assertGreater((Path(directory) / "trace.json").stat().st_size, 0)
            self.assertIsNone(callback.profiler)


if __name__ == "__main__":
    unittest.main()
