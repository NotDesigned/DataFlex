"""Opt-in, bounded training profiles; normal training pays no profiler cost."""

import json
import os
import time
from pathlib import Path

import torch
from transformers import TrainerCallback


class SteadyStateTimingCallback(TrainerCallback):
    """Measure a contiguous post-warmup window on every distributed rank.

    Synchronize only at the two endpoints; intermediate steps retain normal
    execution. Report the maximum rank duration, including data waits, plan
    replacements, scoring, backward, optimizer, and inter-step logging.
    """

    def __init__(self, trainer):
        self.trainer = trainer
        self.warmup_steps = int(os.environ["DATAFLEX_BENCHMARK_WARMUP_STEPS"])
        if self.warmup_steps < 0:
            raise ValueError("benchmark warmup steps cannot be negative")
        self.started = None
        self.result = None

    @staticmethod
    def _synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _start(self):
        self._synchronize()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        self.started = time.perf_counter()

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step != 0 or self.warmup_steps >= state.max_steps:
            raise ValueError("benchmark timing requires a fresh run longer than its warmup")
        self.started = None
        self.result = None
        if self.warmup_steps == 0:
            self._start()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.warmup_steps:
            self._start()
        if state.global_step == state.max_steps and self.started is not None:
            self._synchronize()
            elapsed = time.perf_counter() - self.started
            distributed = torch.distributed.is_initialized()
            if distributed:
                device = (torch.device("cuda", torch.cuda.current_device())
                          if torch.distributed.get_backend() == "nccl" else torch.device("cpu"))
                duration = torch.tensor(elapsed, dtype=torch.float64, device=device)
                torch.distributed.all_reduce(duration, op=torch.distributed.ReduceOp.MAX)
                elapsed = duration.item()
            steps = int(state.global_step) - self.warmup_steps
            batch = int(self.trainer._total_train_batch_size)
            self.result = {
                "start_completed_step": self.warmup_steps,
                "end_completed_step": int(state.global_step),
                "measured_optimizer_steps": steps,
                "global_batch_size": batch,
                "world_size": torch.distributed.get_world_size() if distributed else 1,
                "max_rank_elapsed_seconds": elapsed,
                "samples_per_second": steps * batch / elapsed,
                "nominal_tokens_per_second": steps * batch * int(os.getenv("DATAFLEX_BENCHMARK_SEQUENCE_LENGTH", "2048")) / elapsed,
                "method": "CUDA synchronize and rank barrier at start; CUDA synchronize at end; maximum rank wall duration",
            }

    def on_train_end(self, args, state, control, **kwargs):
        if self.result is None:
            raise RuntimeError("benchmark timing did not reach its final step")
        if int(os.getenv("RANK", str(args.process_index))) != 0:
            return
        mixer = getattr(self.trainer, "mixer", None)
        self.result.update({
            "sampling_plan_steps": os.getenv("DATAFLEX_DOREMI_PLAN_STEPS", "legacy"),
            "sampling_plan_builds": getattr(self.trainer, "_dataflex_plan_build_count", 0),
            "reuse_loader": os.getenv("DATAFLEX_REUSE_MIXTURE_LOADER", "0") == "1",
            "reuse_proxy_loss": bool(getattr(mixer, "reuse_proxy_loss", False)),
            "proxy_loss_reuse_count": getattr(mixer, "proxy_loss_reuse_count", 0),
            "weight_updates": len(getattr(mixer, "weight_history", [])),
            "policy_warmup_steps": self.trainer.finetuning_args.warmup_step,
            "policy_update_steps": self.trainer.finetuning_args.update_step,
            "odm_forward_prefetch": os.getenv("DATAFLEX_ODM_FORWARD_PREFETCH", "0") == "1",
            "odm_forward_prefetch_count": getattr(self.trainer, "_odm_forward_prefetch_count", 0),
            "odm_policy_sync_count": getattr(mixer, "policy_sync_count", 0),
            "odm_feedback_mode": getattr(mixer, "feedback_mode", "last_batch"),
            "doremi_forward_prefetch": os.getenv("DATAFLEX_DOREMI_FORWARD_PREFETCH", "0") == "1",
            "doremi_forward_prefetch_count": getattr(self.trainer, "_doremi_forward_prefetch_count", 0),
            "doremi_reference_dtype": str(getattr(mixer, "resolved_reference_dtype", None) or getattr(mixer, "reference_dtype_spec", "default")),
            "streaming_mixture": os.getenv("DATAFLEX_STREAMING_MIXTURE", "0") == "1",
            "streaming_updates": getattr(getattr(self.trainer, "_dataflex_streaming_sampler", None), "update_count", 0),
            "fused_ce": os.getenv("DATAFLEX_FUSED_CE", "auto"),
        })
        path = Path(args.output_dir) / "steady_state_timing.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.result, indent=2) + "\n")


class TrainingProfileCallback(TrainerCallback):
    """Capture a small window on rank zero, outside the throughput runs.

    Enable with DATAFLEX_PROFILE=1. The window defaults to steps 5--9 and is
    independent of the training budget. CUDA activity is recorded only when
    available. No per-step synchronizations are inserted by this callback.
    """

    def __init__(self):
        self.profiler = None
        self.directory = None

    def on_train_begin(self, args, state, control, **kwargs):
        if int(os.getenv("RANK", str(args.process_index))) != 0:
            return
        self.directory = Path(os.getenv("DATAFLEX_PROFILE_DIR", str(Path(args.output_dir) / "profile")))
        self.directory.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=int(os.getenv("DATAFLEX_PROFILE_WAIT", "5")),
                warmup=int(os.getenv("DATAFLEX_PROFILE_WARMUP", "1")),
                active=int(os.getenv("DATAFLEX_PROFILE_ACTIVE", "3")),
                repeat=1,
            ),
            on_trace_ready=self._save_trace,
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        )
        self.profiler.start()

    def _save_trace(self, profiler):
        profiler.export_chrome_trace(str(self.directory / "trace.json"))
        rows = []
        for event in profiler.key_averages():
            rows.append({
                "name": event.key,
                "count": event.count,
                "cpu_total_us": event.cpu_time_total,
                "cpu_self_us": event.self_cpu_time_total,
                "device_total_us": getattr(event, "device_time_total", 0),
                "device_self_us": getattr(event, "self_device_time_total", 0),
            })
        (self.directory / "operators.json").write_text(json.dumps(rows, indent=2))

    def on_step_end(self, args, state, control, **kwargs):
        if self.profiler is not None:
            self.profiler.step()

    def on_train_end(self, args, state, control, **kwargs):
        self.close()

    def close(self):
        """Release profiling resources on success or interrupted training."""
        profiler, self.profiler = self.profiler, None
        if profiler is not None:
            profiler.stop()
