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
        self._cuda_events = []
        self._step_is_boundary = []
        self._last_boundary_counter = 0
        self._startup_peak_alloc_bytes = 0

    def _boundary_counter(self) -> int:
        builds = int(getattr(self.trainer, "_dataflex_plan_build_count", 0))
        stream_updates = int(getattr(getattr(self.trainer, "_dataflex_streaming_sampler", None), "update_count", 0))
        return builds + stream_updates

    @staticmethod
    def _synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _start(self):
        self._synchronize()
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            self._startup_peak_alloc_bytes = int(torch.cuda.max_memory_allocated(dev))
            torch.cuda.reset_peak_memory_stats(dev)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._cuda_events = [ev]
        else:
            self._cuda_events = []
        self._step_is_boundary = []
        self._last_boundary_counter = self._boundary_counter()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        self.started = time.perf_counter()

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step != 0 or self.warmup_steps >= state.max_steps:
            raise ValueError("benchmark timing requires a fresh run longer than its warmup")
        self.started = None
        self.result = None
        self._cuda_events = []
        self._step_is_boundary = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
        if self.warmup_steps == 0:
            self._start()

    @staticmethod
    def _percentile(sorted_vals: list[float], q: float) -> float:
        if not sorted_vals:
            return 0.0
        if len(sorted_vals) == 1:
            return float(sorted_vals[0])
        pos = (len(sorted_vals) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(sorted_vals) - 1)
        frac = pos - lo
        return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.warmup_steps:
            self._start()
            return
        if self.started is not None and state.global_step > self.warmup_steps:
            cur_counter = self._boundary_counter()
            self._step_is_boundary.append(cur_counter > self._last_boundary_counter)
            self._last_boundary_counter = cur_counter
            if torch.cuda.is_available():
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                self._cuda_events.append(ev)

        if state.global_step == state.max_steps and self.started is not None:
            self._synchronize()
            elapsed = time.perf_counter() - self.started
            cuda_ok = torch.cuda.is_available()
            if cuda_ok:
                dev = torch.cuda.current_device()
                steady_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
                steady_reserved_mib = float(torch.cuda.max_memory_reserved(dev)) / (1024.0 ** 2)
                startup_alloc_mib = float(self._startup_peak_alloc_bytes) / (1024.0 ** 2)
            else:
                steady_alloc_mib = 0.0
                steady_reserved_mib = 0.0
                startup_alloc_mib = 0.0

            step_gpu_ms = []
            if cuda_ok and len(self._cuda_events) >= 2:
                step_gpu_ms = [
                    float(self._cuda_events[i].elapsed_time(self._cuda_events[i + 1]))
                    for i in range(len(self._cuda_events) - 1)
                ]
            self._cuda_events = []

            distributed = torch.distributed.is_initialized()
            if distributed:
                device = (torch.device("cuda", torch.cuda.current_device())
                          if torch.distributed.get_backend() == "nccl" else torch.device("cpu"))
                stats_vec = torch.tensor(
                    [elapsed, startup_alloc_mib, steady_alloc_mib, steady_reserved_mib],
                    dtype=torch.float64,
                    device=device,
                )
                torch.distributed.all_reduce(stats_vec, op=torch.distributed.ReduceOp.MAX)
                elapsed, startup_alloc_mib, steady_alloc_mib, steady_reserved_mib = [
                    float(x) for x in stats_vec.cpu().tolist()
                ]
            steps = int(state.global_step) - self.warmup_steps
            batch = int(self.trainer._total_train_batch_size)
            world = torch.distributed.get_world_size() if distributed else 1
            seq_len = int(os.getenv("DATAFLEX_BENCHMARK_SEQUENCE_LENGTH", "2048"))
            nom_tok_s = steps * batch * seq_len / elapsed

            latency_summary = {"mean_wall_ms": elapsed * 1000.0 / max(1, steps)}
            if step_gpu_ms:
                s_all = sorted(step_gpu_ms)
                normal_ms = sorted(
                    ms for ms, is_b in zip(step_gpu_ms, self._step_is_boundary) if not is_b
                )
                boundary_ms = sorted(
                    ms for ms, is_b in zip(step_gpu_ms, self._step_is_boundary) if is_b
                )
                latency_summary.update({
                    "gpu_mean_ms": sum(s_all) / len(s_all),
                    "gpu_p50_ms": self._percentile(s_all, 0.50),
                    "gpu_p95_ms": self._percentile(s_all, 0.95),
                    "gpu_p99_ms": self._percentile(s_all, 0.99),
                    "gpu_max_ms": s_all[-1],
                    "normal_step_count": len(normal_ms),
                    "boundary_step_count": len(boundary_ms),
                    "normal_step_p50_ms": self._percentile(normal_ms, 0.50) if normal_ms else None,
                    "boundary_step_p50_ms": self._percentile(boundary_ms, 0.50) if boundary_ms else None,
                })

            self.result = {
                "start_completed_step": self.warmup_steps,
                "end_completed_step": int(state.global_step),
                "measured_optimizer_steps": steps,
                "global_batch_size": batch,
                "world_size": world,
                "max_rank_elapsed_seconds": elapsed,
                "mean_step_wall_ms": elapsed * 1000.0 / max(1, steps),
                "samples_per_second": steps * batch / elapsed,
                "steps_per_second": steps / elapsed,
                "nominal_tokens_per_second": nom_tok_s,
                "tokens_per_second_per_gpu": nom_tok_s / max(1, world),
                "memory_mib": {
                    "startup_peak_allocated_mib": startup_alloc_mib,
                    "steady_peak_allocated_mib": steady_alloc_mib,
                    "steady_peak_reserved_mib": steady_reserved_mib,
                },
                "step_latency": latency_summary,
                "method": "CUDA synchronize and rank barrier at start; CUDA synchronize at end; maximum rank wall duration and peak VRAM",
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
            "ado_solver_backend": getattr(mixer, "solver_backend", None),
            "ado_collection_mode": getattr(mixer, "step_collection_mode", None),
            "ado_fit_count": getattr(mixer, "fit_count", 0),
            "ado_last_fit_ms": getattr(mixer, "last_fit_ms", 0.0),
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
