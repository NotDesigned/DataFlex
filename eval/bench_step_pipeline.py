#!/usr/bin/env python3
"""Module S: Standalone Per-Step Speed, Latency (p50/p95/boundary) & GPU VRAM Benchmark.

Compares 21 configurations across the static baseline, ODM, DoReMi and ADO.
Use --report-workers to reproduce the worker counts recorded for Table 3.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from common import (
    TIER_PRESETS,
    ensure_eval_data,
    ensure_synthetic_ref_checkpoint,
    run_dataflex_train,
    write_components_yaml,
    write_train_yaml,
)


def build_step_specs(
    *,
    natural_props: list[float],
    uniform_props: list[float],
    s_warmup: int,
    odm_win: int,
    d_win: str,
    ado_win: int | None = None,
) -> list[dict[str, Any]]:
    odm_pol_warmup = min(4, max(1, s_warmup))
    ado_u = int(ado_win if ado_win is not None else odm_win)
    ado_pol_warmup = min(4, max(2, s_warmup))
    doremi_legacy_warmup = max(1, min(5, s_warmup))
    return [
        # ==================================================================
        # 1. Baseline (Static Natural Proportions) — 2 Stages
        # ==================================================================
        {
            "method": "baseline",
            "family": "Baseline",
            "variant": "B0_static",
            "stage_label": "Upstream",
            "preset_tags": {"core", "full_ladder", "fast_only"},
            "description": "Upstream static natural-proportion mixture (eager FP32 CE)",
            "component": "static",
            "static_mix": True,
            "init_props": natural_props,
            "warmup_step": 0,
            "update_step": 0,
            "comp_kw": {},
            "env": {"DATAFLEX_FUSED_CE": "eager"},
        },
        {
            "method": "baseline",
            "family": "Baseline",
            "variant": "B1_static_triton",
            "stage_label": "P1 Final",
            "preset_tags": {"full_ladder", "fast_only"},
            "description": "+ P1 Triton online-softmax fused CE + systematic_remainder",
            "component": "static",
            "static_mix": True,
            "init_props": natural_props,
            "warmup_step": 0,
            "update_step": 0,
            "comp_kw": {},
            "env": {
                "DATAFLEX_FUSED_CE": "triton",
                "DATAFLEX_MIXTURE_ALLOCATION": "systematic_remainder",
            },
        },
        # ==================================================================
        # 2. ODM Progressive Ladder (Upstream -> Phase 1 -> P0 -> P1) — 7 Stages
        # ==================================================================
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O_up_upstream",
            "stage_label": "Upstream (OpenDCAI)",
            "preset_tags": {"full_ladder"},
            "description": "True Upstream: local-only policy (sync=False) + loader rebuild + empty_cache + eager CE",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "last_batch", "odm_sync_policy": False},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O0_rebuild",
            "stage_label": "Step 1: Global Sync",
            "preset_tags": {"core", "full_ladder"},
            "description": "+ Cross-rank global policy sync (fixes DDP divergence; still rebuild + empty_cache)",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "last_batch", "odm_sync_policy": True},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O1_workers",
            "stage_label": "Step 2: Worker Reuse",
            "preset_tags": {"full_ladder"},
            "description": "+ Persistent DataLoader worker reuse across dynamic mixture windows",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "last_batch", "odm_sync_policy": True},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O2_workers_prefetch",
            "stage_label": "Step 3: Fwd Prefetch",
            "preset_tags": {"core", "full_ladder"},
            "description": "+ Forward-end CPU worker batch prefetch overlapped with backward",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "last_batch", "odm_sync_policy": True},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_ODM_FORWARD_PREFETCH": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O3_p0_async_nocache",
            "stage_label": "Step 4 (P0): Zero-Sync",
            "preset_tags": {"full_ladder"},
            "description": "+ P0 zero-sync GPU staging + remove boundary empty_cache() + buffered logs",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "last_batch", "odm_sync_policy": True},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_ODM_FORWARD_PREFETCH": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O4_p0_p1_win_triton",
            "stage_label": "Step 5 (P0/P1): Win+Triton",
            "preset_tags": {"full_ladder"},
            "description": "+ Full-window per-sample GPU scatter_add_ feedback + Triton fused CE",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "window", "odm_sync_policy": True},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_ODM_FORWARD_PREFETCH": "1",
                "DATAFLEX_ODM_FEEDBACK_MODE": "window",
                "DATAFLEX_FUSED_CE": "triton",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
            },
        },
        {
            "method": "odm",
            "family": f"ODM(U={odm_win})",
            "variant": "O5_p0_p1_full",
            "stage_label": "Step 6 (P1 Final): O(K) Stream",
            "preset_tags": {"core", "full_ladder", "fast_only"},
            "description": "+ O(K) StreamingMixtureSampler + systematic_remainder (zero Arrow rebuild / zero reset)",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": odm_pol_warmup,
            "update_step": odm_win,
            "comp_kw": {"odm_warmup": 2, "odm_feedback_mode": "window", "odm_sync_policy": True},
            "env": {
                "DATAFLEX_STREAMING_MIXTURE": "1",
                "DATAFLEX_MIXTURE_ALLOCATION": "systematic_remainder",
                "DATAFLEX_ODM_FEEDBACK_MODE": "window",
                "DATAFLEX_FUSED_CE": "triton",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
            },
        },
        # ==================================================================
        # 3. DoReMi Stage-2 Progressive Ladder (Upstream -> Phase 1 -> P0 -> P1) — 7 Stages
        # ==================================================================
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D_up_upstream_boundary",
            "stage_label": "Upstream (OpenDCAI)",
            "preset_tags": {"full_ladder"},
            "description": "True Upstream: every-step Arrow & worker rebuild + boundary extra proxy fwd + FP32 ref + empty_cache + eager CE",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": doremi_legacy_warmup,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "boundary",
                "doremi_reuse_loss": False,
                "doremi_ref_dtype": "proxy_storage",
                "doremi_inf_mode": False,
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D0_recompute_fp32ref",
            "stage_label": "Step 1: Decoupled Plan",
            "preset_tags": {"core", "full_ladder"},
            "description": "+ Same-step scoring + decoupled uniform plan window (avoids every-step rebuild; still 2x proxy fwd + FP32 ref)",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": 0,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "same_step",
                "doremi_reuse_loss": False,
                "doremi_ref_dtype": "proxy_storage",
                "doremi_inf_mode": False,
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_DOREMI_PLAN_STEPS": d_win,
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D1_workers",
            "stage_label": "Step 2: Worker Reuse",
            "preset_tags": {"full_ladder"},
            "description": "+ Persistent DataLoader worker reuse across uniform plan windows",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": 0,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "same_step",
                "doremi_reuse_loss": False,
                "doremi_ref_dtype": "proxy_storage",
                "doremi_inf_mode": False,
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_DOREMI_PLAN_STEPS": d_win,
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D2_workers_loss_reuse",
            "stage_label": "Step 3: Proxy Loss Reuse",
            "preset_tags": {"full_ladder"},
            "description": "+ Reuse live training forward per-token loss (eliminates duplicate 2nd proxy forward)",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": 0,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "same_step",
                "doremi_reuse_loss": True,
                "doremi_ref_dtype": "proxy_storage",
                "doremi_inf_mode": False,
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_DOREMI_PLAN_STEPS": d_win,
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D3_workers_loss_prefetch",
            "stage_label": "Step 4: Fwd Prefetch",
            "preset_tags": {"core", "full_ladder"},
            "description": "+ Forward-end CPU worker prefetch (still FP32 ref + eager CE + boundary empty_cache)",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": 0,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "same_step",
                "doremi_reuse_loss": True,
                "doremi_ref_dtype": "proxy_storage",
                "doremi_inf_mode": False,
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_DOREMI_FORWARD_PREFETCH": "1",
                "DATAFLEX_DOREMI_PLAN_STEPS": d_win,
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D4_p0_bf16ref_infmode",
            "stage_label": "Step 5 (P0): BF16 Ref",
            "preset_tags": {"full_ladder"},
            "description": "+ P0 native BF16 Reference + inference_mode + GPU weight cache + remove empty_cache()",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": 0,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "same_step",
                "doremi_reuse_loss": True,
                "doremi_ref_dtype": "bf16",
                "doremi_inf_mode": True,
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_DOREMI_FORWARD_PREFETCH": "1",
                "DATAFLEX_DOREMI_PLAN_STEPS": d_win,
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "doremi",
            "family": f"DoReMi(plan={d_win})",
            "variant": "D5_p0_p1_full",
            "stage_label": "Step 6 (P1 Final): Triton+Stream",
            "preset_tags": {"core", "full_ladder", "fast_only"},
            "description": "+ P1 Triton online-softmax fused CE (Proxy & Ref) + O(K) StreamingMixtureSampler",
            "component": "doremi",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": 0,
            "update_step": 1,
            "comp_kw": {
                "doremi_timing": "same_step",
                "doremi_reuse_loss": True,
                "doremi_ref_dtype": "bf16",
                "doremi_inf_mode": True,
            },
            "env": {
                "DATAFLEX_STREAMING_MIXTURE": "1",
                "DATAFLEX_FUSED_CE": "triton",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
            },
        },
        # ==================================================================
        # 4. ADO Progressive Ladder (Naive SciPy Port -> GPU L-BFGS + Triton + Stream) — 5 Stages
        # ==================================================================
        {
            "method": "ado",
            "family": f"ADO(U={ado_u})",
            "variant": "A0_naive_scipy_rebuild",
            "stage_label": "Ref Port (CPU SciPy)",
            "preset_tags": {"core", "full_ladder"},
            "description": "Naive ADO port: per-step .cpu() sync + CPU SciPy 512xK L-BFGS + loader rebuild + empty_cache + eager CE",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": ado_pol_warmup,
            "update_step": ado_u,
            "comp_kw": {
                "ado_warmup": ado_pol_warmup,
                "ado_ignore_steps": 1,
                "ado_solver_backend": "cpu_scipy",
                "ado_collection_mode": "sync_step",
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "ado",
            "family": f"ADO(U={ado_u})",
            "variant": "A1_workers_nocache",
            "stage_label": "Step 1: Worker+NoCache",
            "preset_tags": {"full_ladder"},
            "description": "+ Persistent DataLoader worker reuse + remove boundary empty_cache() (exposes CPU SciPy L-BFGS stall)",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": ado_pol_warmup,
            "update_step": ado_u,
            "comp_kw": {
                "ado_warmup": ado_pol_warmup,
                "ado_ignore_steps": 1,
                "ado_solver_backend": "cpu_scipy",
                "ado_collection_mode": "sync_step",
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "ado",
            "family": f"ADO(U={ado_u})",
            "variant": "A2_gpu_solver_zerosync",
            "stage_label": "Step 2 (P0): GPU L-BFGS",
            "preset_tags": {"core", "full_ladder"},
            "description": "+ Vectorized GPU batched L-BFGS solver (512xK in parallel) + zero-sync GPU window ring buffer",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": ado_pol_warmup,
            "update_step": ado_u,
            "comp_kw": {
                "ado_warmup": ado_pol_warmup,
                "ado_ignore_steps": 1,
                "ado_solver_backend": "gpu_batched",
                "ado_collection_mode": "gpu_window",
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
        },
        {
            "method": "ado",
            "family": f"ADO(U={ado_u})",
            "variant": "A3_triton_ce",
            "stage_label": "Step 3 (P1): +Triton CE",
            "preset_tags": {"full_ladder"},
            "description": "+ Triton online-softmax fused per-token CE (eliminates [B*S, V] FP32 logits materialization)",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": ado_pol_warmup,
            "update_step": ado_u,
            "comp_kw": {
                "ado_warmup": ado_pol_warmup,
                "ado_ignore_steps": 1,
                "ado_solver_backend": "gpu_batched",
                "ado_collection_mode": "gpu_window",
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
                "DATAFLEX_FUSED_CE": "triton",
            },
        },
        {
            "method": "ado",
            "family": f"ADO(U={ado_u})",
            "variant": "A4_p0_p1_full",
            "stage_label": "Step 4 (P1 Final): +O(K) Stream",
            "preset_tags": {"core", "full_ladder", "fast_only"},
            "description": "+ O(K) StreamingMixtureSampler + systematic_remainder (zero Arrow rebuild / zero reset)",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": ado_pol_warmup,
            "update_step": ado_u,
            "comp_kw": {
                "ado_warmup": ado_pol_warmup,
                "ado_ignore_steps": 1,
                "ado_solver_backend": "gpu_batched",
                "ado_collection_mode": "gpu_window",
            },
            "env": {
                "DATAFLEX_STREAMING_MIXTURE": "1",
                "DATAFLEX_MIXTURE_ALLOCATION": "systematic_remainder",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_BUFFER_WEIGHT_LOGS": "1",
                "DATAFLEX_FUSED_CE": "triton",
            },
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Per-Step Speed, Latency & VRAM Benchmark.")
    parser.add_argument("--tier", choices=["smoke", "standard", "full"], default="smoke")
    parser.add_argument("--preset", choices=["core", "full_ladder", "fast_only"], default="core")
    parser.add_argument(
        "--methods",
        type=str,
        default="baseline,odm,doremi,ado",
        help="Comma-separated: baseline,odm,doremi,ado",
    )
    parser.add_argument("--variants", type=str, default="", help="Explicit comma-separated variant names to run")
    parser.add_argument("--list-variants", action="store_true", help="List available step-benchmark variants and exit")
    parser.add_argument("--gpus", type=str, default="0,1")
    parser.add_argument("--domains", type=str, default="wiki_demo,c4_demo")
    parser.add_argument("--steps", type=int, default=None, help="Override total benchmark steps per run")
    parser.add_argument("--warmup", type=int, default=None, help="Override warmup steps excluded from steady-state")
    parser.add_argument("--rounds", type=int, default=None, help="Override rotating-order repetitions")
    parser.add_argument("--cutoff-len", type=int, default=None, help="Override sequence cutoff length")
    parser.add_argument("--odm-window", type=int, default=None, help="Override ODM dynamic update interval")
    parser.add_argument("--doremi-plan-window", type=str, default=None, help="Override DoReMi decoupled plan steps")
    workers = parser.add_mutually_exclusive_group()
    workers.add_argument("--num-workers", type=int, default=None, help="Override dataloader_num_workers")
    workers.add_argument("--report-workers", action="store_true",
                         help="Use the per-variant worker counts in the final report's Table 3")
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse completed steady_state_timing.json runs")
    parser.add_argument("--timeout-sec", type=int, default=300, help="Per-variant timeout; slow/stuck runs mark TIMEOUT")
    parser.add_argument("--fail-fast", action="store_true", help="Abort immediately on first OOM/TIMEOUT instead of continuing")
    parser.add_argument("--ref-checkpoint", type=Path, default=None, help="Optional existing DoReMi reference dir")
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--workspace", type=Path, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    eval_dir = Path(__file__).resolve().parent
    tier_cfg = TIER_PRESETS[args.tier]
    report_workers = {}
    if args.report_workers:
        evidence = project_root / "reports/evidence/final-local-results.json"
        recorded = json.loads(evidence.read_text(encoding="utf-8"))["single_gpu"]
        report_workers = {row["variant"]: row["workers"] for row in recorded}

    def worker_count(variant: str) -> int:
        if args.report_workers:
            return int(report_workers[variant])
        return int(args.num_workers if args.num_workers is not None else tier_cfg["num_workers"])

    s_steps = int(args.steps or tier_cfg["speed_steps"])
    s_warmup = int(args.warmup if args.warmup is not None else tier_cfg["speed_warmup"])
    rounds = int(args.rounds or tier_cfg["speed_rounds"])
    cutoff_len = int(args.cutoff_len or tier_cfg["cutoff_len"])
    odm_win = int(args.odm_window or tier_cfg["odm_window"])
    d_win = str(args.doremi_plan_window or tier_cfg["doremi_plan_window"])

    dummy_specs = build_step_specs(
        natural_props=[0.5, 0.5],
        uniform_props=[0.5, 0.5],
        s_warmup=s_warmup,
        odm_win=odm_win,
        d_win=d_win,
    )
    if args.list_variants:
        for sp in dummy_specs:
            print(
                f"{sp['variant']:26s} [{sp['method']:8s}] ({sp['stage_label']}) "
                f"workers={worker_count(sp['variant'])} presets={sorted(sp['preset_tags'])} :: {sp['description']}"
            )
        return

    source_dir = args.source_dir or (project_root / "data")
    model_dir = args.model_dir or (project_root / "docker" / "assets" / "qwen25-0.5b-from-scratch")
    workspace = args.workspace or (project_root / "runs" / f"eval_suite_{args.tier}")
    workspace.mkdir(parents=True, exist_ok=True)

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    nproc = max(1, len(gpu_list))
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]

    data_manifest = ensure_eval_data(
        python_bin=sys.executable,
        project_root=project_root,
        eval_dir=eval_dir,
        workspace=workspace,
        source_dir=source_dir,
        model_dir=model_dir,
        domains=domains,
        cutoff_len=cutoff_len,
    )
    raw_dir = Path(data_manifest["raw_dir"])
    tokenized_dir = Path(data_manifest["tokenized_path"])
    natural_props = data_manifest["packed_natural_proportions"]
    uniform_props = data_manifest["uniform_proportions"]

    all_specs = build_step_specs(
        natural_props=natural_props,
        uniform_props=uniform_props,
        s_warmup=s_warmup,
        odm_win=odm_win,
        d_win=d_win,
    )

    if args.variants.strip():
        wanted = {v.strip() for v in args.variants.split(",") if v.strip()}
        selected_specs = [sp for sp in all_specs if sp["variant"] in wanted]
        missing = wanted - {sp["variant"] for sp in selected_specs}
        if missing:
            raise ValueError(f"Unknown --variants {sorted(missing)}; use --list-variants to inspect valid names.")
    else:
        wanted_methods = {m.strip().lower() for m in args.methods.split(",") if m.strip()}
        selected_specs = [
            sp for sp in all_specs if sp["method"] in wanted_methods and args.preset in sp["preset_tags"]
        ]

    if not selected_specs:
        raise ValueError("No step benchmark variants matched the filter criteria.")

    ref_ckpt: Path | None = args.ref_checkpoint
    if ref_ckpt is None and any(sp["method"] == "doremi" for sp in selected_specs):
        trained_ref = workspace / "shared_doremi_step1_ref"
        if (trained_ref / "model.safetensors").is_file():
            ref_ckpt = trained_ref
        else:
            ref_ckpt = ensure_synthetic_ref_checkpoint(
                model_dir=model_dir,
                target_dir=workspace / "synthetic_doremi_ref",
            )

    speed_runs_manifest: list[dict[str, Any]] = []
    for r in range(1, rounds + 1):
        shift = (r - 1) % len(selected_specs)
        round_specs = selected_specs[shift:] + selected_specs[:shift]
        for sp in round_specs:
            out_dir = workspace / "track_s" / sp["variant"] / f"r{r}"
            if args.reuse_existing and (out_dir / "steady_state_timing.json").is_file():
                print(f"[step_bench] Reusing existing {sp['variant']}/r{r}/steady_state_timing.json")
                speed_runs_manifest.append(
                    {
                        "family": sp["family"],
                        "variant": sp["variant"],
                        "stage_label": sp["stage_label"],
                        "description": sp["description"],
                        "round": r,
                        "output_dir": str(out_dir),
                        "status": "OK",
                        "error": "",
                    }
                )
                continue
            comp_path = out_dir / "components.yaml"
            yaml_path = out_dir / f"{sp['variant']}_r{r}.yaml"
            write_components_yaml(
                comp_path,
                natural_props=natural_props,
                uniform_props=uniform_props,
                ref_ckpt=ref_ckpt,
                **sp["comp_kw"],
            )
            num_w = worker_count(sp["variant"])
            write_train_yaml(
                yaml_path,
                model_dir=model_dir,
                raw_dir=raw_dir,
                tokenized_dir=tokenized_dir,
                domains=domains,
                output_dir=out_dir,
                components_cfg=comp_path,
                component_name=sp["component"],
                static_mix=sp["static_mix"],
                init_props=sp["init_props"],
                cutoff_len=cutoff_len,
                train_steps=s_steps,
                warmup_step=sp["warmup_step"],
                update_step=sp["update_step"],
                num_workers=num_w,
                per_device_batch_size=args.per_device_batch_size,
            )
            outcome = run_dataflex_train(
                python_bin=sys.executable,
                project_root=project_root,
                train_yaml=yaml_path,
                gpus=args.gpus,
                nproc_per_node=nproc,
                extra_env={
                    **sp["env"],
                    "DATAFLEX_SKIP_MODEL_SAVE": "1",
                    "DATAFLEX_BENCHMARK_WARMUP_STEPS": str(s_warmup),
                    "DATAFLEX_BENCHMARK_SEQUENCE_LENGTH": str(cutoff_len),
                },
                timeout_sec=args.timeout_sec,
                allow_failure=not args.fail_fast,
            )
            speed_runs_manifest.append(
                {
                    "family": sp["family"],
                    "variant": sp["variant"],
                    "stage_label": sp["stage_label"],
                    "description": sp["description"],
                    "round": r,
                    "output_dir": str(out_dir),
                    "status": outcome["status"],
                    "error": outcome.get("error", ""),
                }
            )

    manifest_file = workspace / "step_bench_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "mode": "step",
                "tier": args.tier,
                "model": "Qwen2.5-0.5B (from scratch)",
                "cutoff_len": cutoff_len,
                "world_size": nproc,
                "domains": domains,
                "speed_runs": speed_runs_manifest,
                "quality_runs": [],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report_dir = workspace / "reports_step"
    subprocess.run(
        [
            sys.executable,
            str(eval_dir / "audit_non_degradation.py"),
            "--run-manifest",
            str(manifest_file),
            "--output-dir",
            str(report_dir),
            "--prefix",
            "step_bench",
        ],
        check=True,
    )
    print(f"\n[step_bench] COMPLETE! Standalone per-step speed/VRAM reports at: {report_dir}")


if __name__ == "__main__":
    main()
