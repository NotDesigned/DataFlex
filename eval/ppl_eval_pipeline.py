#!/usr/bin/env python3
"""Module Q: Standalone Overall PPL, Multi-Domain Convergence & Non-Degradation Pipeline.

Decoupled from per-step microbenchmarking:
  - ``--suite optimized`` runs ONLY the fast optimized paths (Baseline + ODM_P0P1 + DoReMi
    Stage 1 -> Stage 2 Opt -> Stage 3 Final) so environments where unoptimized rebuild/FP32
    variants are too slow or OOM can still run end-to-end PPL & policy health evaluation!
  - ``--suite full`` adds the unoptimized Control runs to audit Track Q1 numerical/trajectory
    equivalence gates (``|ΔL_train|``, ``||Δw||_inf``, ``cos(w)``, ``ΔMacroPPL%``).
  - Supports cherry-picking via ``--models`` and fault-tolerant execution via ``--continue-on-error``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from common import (
    TIER_PRESETS,
    ensure_eval_data,
    resolve_checkpoint_dir,
    run_dataflex_train,
    write_components_yaml,
    write_train_yaml,
)


def build_quality_jobs(
    *,
    natural_props: list[float],
    uniform_props: list[float],
    q_warmup: int,
    q_update: int,
) -> list[dict[str, Any]]:
    odm_w = max(1, q_warmup // 2)
    return [
        {
            "name": "Baseline_Static",
            "suites": {"optimized", "full"},
            "needs_ref": False,
            "description": "Fixed natural-proportion static baseline",
            "component": "static",
            "static_mix": True,
            "init_props": natural_props,
            "warmup_step": 0,
            "update_step": 0,
            "comp_kw": {},
            "env": {"DATAFLEX_FUSED_CE": "triton"},
            "equivalence_control": None,
        },
        {
            "name": "ODM_Control_Rebuild",
            "suites": {"full"},
            "needs_ref": False,
            "description": "Unoptimized ODM control (last_batch, loader rebuild, eager CE)",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": q_warmup,
            "update_step": q_update,
            "comp_kw": {"odm_warmup": odm_w, "odm_feedback_mode": "last_batch"},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
            "equivalence_control": None,
        },
        {
            "name": "ODM_Equiv_Opt",
            "suites": {"full"},
            "needs_ref": False,
            "description": "System-equivalent optimized ODM (workers + prefetch + async GPU staging)",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": q_warmup,
            "update_step": q_update,
            "comp_kw": {"odm_warmup": odm_w, "odm_feedback_mode": "last_batch"},
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_ODM_FORWARD_PREFETCH": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_FUSED_CE": "eager",
            },
            "equivalence_control": "ODM_Control_Rebuild",
        },
        {
            "name": "ODM_P0P1_Window_Stream",
            "suites": {"optimized", "full"},
            "needs_ref": False,
            "description": "P0/P1 ODM (full-window per-sample GPU accum + O(K) unbiased stream + Triton CE)",
            "component": "odm",
            "static_mix": False,
            "init_props": uniform_props,
            "warmup_step": q_warmup,
            "update_step": q_update,
            "comp_kw": {"odm_warmup": odm_w, "odm_feedback_mode": "window"},
            "env": {
                "DATAFLEX_STREAMING_MIXTURE": "1",
                "DATAFLEX_MIXTURE_ALLOCATION": "systematic_remainder",
                "DATAFLEX_ODM_FEEDBACK_MODE": "window",
                "DATAFLEX_FUSED_CE": "triton",
            },
            "equivalence_control": None,
        },
        {
            "name": "ADO_Control_SciPy",
            "suites": {"full"},
            "needs_ref": False,
            "description": "Unoptimized ADO control (per-step CPU sync + CPU SciPy L-BFGS + loader rebuild + eager CE)",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": q_warmup,
            "update_step": q_update,
            "comp_kw": {
                "ado_warmup": q_warmup,
                "ado_ignore_steps": max(1, q_warmup // 2),
                "ado_solver_backend": "cpu_scipy",
                "ado_collection_mode": "sync_step",
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "0",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "1",
                "DATAFLEX_FUSED_CE": "eager",
            },
            "equivalence_control": None,
        },
        {
            "name": "ADO_Equiv_GPU_Solver",
            "suites": {"full"},
            "needs_ref": False,
            "description": "System-equivalent ADO (batched GPU L-BFGS + zero-sync GPU window + worker reuse)",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": q_warmup,
            "update_step": q_update,
            "comp_kw": {
                "ado_warmup": q_warmup,
                "ado_ignore_steps": max(1, q_warmup // 2),
                "ado_solver_backend": "gpu_batched",
                "ado_collection_mode": "gpu_window",
            },
            "env": {
                "DATAFLEX_REUSE_MIXTURE_LOADER": "1",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_FUSED_CE": "eager",
            },
            "equivalence_control": "ADO_Control_SciPy",
        },
        {
            "name": "ADO_P0P1_Full",
            "suites": {"optimized", "full"},
            "needs_ref": False,
            "description": "P0/P1 ADO (batched GPU L-BFGS + zero-sync GPU window + Triton CE + O(K) unbiased stream)",
            "component": "ado",
            "static_mix": False,
            "init_props": natural_props,
            "warmup_step": q_warmup,
            "update_step": q_update,
            "comp_kw": {
                "ado_warmup": q_warmup,
                "ado_ignore_steps": max(1, q_warmup // 2),
                "ado_solver_backend": "gpu_batched",
                "ado_collection_mode": "gpu_window",
            },
            "env": {
                "DATAFLEX_STREAMING_MIXTURE": "1",
                "DATAFLEX_MIXTURE_ALLOCATION": "systematic_remainder",
                "DATAFLEX_EMPTY_CACHE_ON_UPDATE": "0",
                "DATAFLEX_FUSED_CE": "triton",
            },
            "equivalence_control": None,
        },
        {
            "name": "DoReMi_Stage2_Control",
            "suites": {"full"},
            "needs_ref": True,
            "description": "Unoptimized same-step DoReMi Proxy (rebuild + recompute + FP32 ref + eager CE)",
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
                "DATAFLEX_DOREMI_PLAN_STEPS": str(q_update),
                "DATAFLEX_FUSED_CE": "eager",
            },
            "equivalence_control": None,
        },
        {
            "name": "DoReMi_Stage2_P0P1_Opt",
            "suites": {"optimized", "full"},
            "needs_ref": True,
            "description": "P0/P1 same-step DoReMi Proxy (workers + loss reuse + BF16 ref + Triton CE)",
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
                "DATAFLEX_DOREMI_PLAN_STEPS": str(q_update),
                "DATAFLEX_FUSED_CE": "triton",
            },
            "equivalence_control": "DoReMi_Stage2_Control",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Overall PPL & Non-Degradation Pipeline.")
    parser.add_argument("--tier", choices=["smoke", "standard", "full"], default="smoke")
    parser.add_argument(
        "--suite",
        choices=["optimized", "full"],
        default="full",
        help="'optimized' skips slow legacy control runs; 'full' includes Q1 control vs opt equivalence pairs",
    )
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated model names to run")
    parser.add_argument("--list-models", action="store_true", help="List available quality/PPL models and exit")
    parser.add_argument("--skip-doremi-stage3", action="store_true")
    parser.add_argument("--gpus", type=str, default="0,1")
    parser.add_argument("--domains", type=str, default="wiki_demo,c4_demo")
    parser.add_argument("--steps", type=int, default=None, help="Override training steps for quality models")
    parser.add_argument("--ref-steps", type=int, default=None, help="Override DoReMi Stage-1 reference steps")
    parser.add_argument("--cutoff-len", type=int, default=None)
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--continue-on-error", action="store_true", help="Continue if an unoptimized job OOMs/times out")
    parser.add_argument("--ref-checkpoint", type=Path, default=None)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--run-lm-eval", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    eval_dir = Path(__file__).resolve().parent
    tier_cfg = TIER_PRESETS[args.tier]

    q_steps = int(args.steps or tier_cfg["quality_steps"])
    q_warmup = int(tier_cfg["quality_warmup"])
    q_update = int(tier_cfg["quality_update"])
    ref_steps = int(args.ref_steps or tier_cfg["ref_steps"])
    cutoff_len = int(args.cutoff_len or tier_cfg["cutoff_len"])

    preview_jobs = build_quality_jobs(
        natural_props=[0.5, 0.5], uniform_props=[0.5, 0.5], q_warmup=q_warmup, q_update=q_update
    )
    if args.list_models:
        for jb in preview_jobs:
            print(f"{jb['name']:26s} suites={sorted(jb['suites'])} :: {jb['description']}")
        print(f"{'DoReMi_Stage3_Final':26s} suites=['full', 'optimized'] :: Final model trained with Stage-2 learned ᾱ")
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
    data_manifest_path = workspace / "eval_data_manifest.json"
    raw_dir = Path(data_manifest["raw_dir"])
    tokenized_dir = Path(data_manifest["tokenized_path"])
    natural_props = data_manifest["packed_natural_proportions"]
    uniform_props = data_manifest["uniform_proportions"]

    all_jobs = build_quality_jobs(
        natural_props=natural_props,
        uniform_props=uniform_props,
        q_warmup=q_warmup,
        q_update=q_update,
    )
    if args.models.strip():
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        run_stage3_explicit = "DoReMi_Stage3_Final" in wanted
        wanted.discard("DoReMi_Stage3_Final")
        selected_jobs = [jb for jb in all_jobs if jb["name"] in wanted]
    else:
        selected_jobs = [jb for jb in all_jobs if args.suite in jb["suites"]]
        run_stage3_explicit = not args.skip_doremi_stage3

    ref_ckpt: Path | None = args.ref_checkpoint
    if ref_ckpt is None and any(jb["needs_ref"] for jb in selected_jobs):
        ref_root = workspace / "shared_doremi_step1_ref"
        try:
            ref_ckpt = resolve_checkpoint_dir(ref_root, ref_steps)
            print(f"[ppl_eval] Reusing trained DoReMi Stage-1 reference: {ref_ckpt}")
        except FileNotFoundError:
            print("[ppl_eval] Training shared DoReMi Stage-1 reference model...")
            ref_comp = ref_root / "components.yaml"
            ref_yaml = ref_root / "train_ref.yaml"
            write_components_yaml(ref_comp, natural_props=uniform_props, uniform_props=uniform_props, ref_ckpt=None)
            write_train_yaml(
                ref_yaml,
                model_dir=model_dir,
                raw_dir=raw_dir,
                tokenized_dir=tokenized_dir,
                domains=domains,
                output_dir=ref_root,
                components_cfg=ref_comp,
                component_name="static",
                static_mix=True,
                init_props=uniform_props,
                cutoff_len=cutoff_len,
                train_steps=ref_steps,
                warmup_step=0,
                update_step=0,
                num_workers=tier_cfg["num_workers"],
            )
            run_dataflex_train(
                python_bin=sys.executable,
                project_root=project_root,
                train_yaml=ref_yaml,
                gpus=args.gpus,
                nproc_per_node=nproc,
                extra_env={"DATAFLEX_SKIP_MODEL_SAVE": "0", "DATAFLEX_FUSED_CE": "triton"},
                timeout_sec=args.timeout_sec,
                allow_failure=False,
            )
            ref_ckpt = resolve_checkpoint_dir(ref_root, ref_steps)

    def eval_ckpt(ckpt_dir: Path, out_json: Path) -> None:
        env = os.environ.copy()
        env["PATH"] = f"{Path(sys.executable).resolve().parent}:{env.get('PATH', '')}"
        env["PYTHONPATH"] = f"{project_root / 'src'}:{env.get('PYTHONPATH', '')}"
        env["CUDA_VISIBLE_DEVICES"] = gpu_list[0]
        cmd = [
            sys.executable,
            str(eval_dir / "eval_domain_ppl.py"),
            "--checkpoint",
            str(ckpt_dir),
            "--tokenizer-dir",
            str(model_dir),
            "--data-manifest",
            str(data_manifest_path),
            "--output",
            str(out_json),
            "--device",
            "cuda:0",
        ]
        if args.run_lm_eval:
            cmd.append("--run-lm-eval")
        subprocess.run(cmd, env=env, check=True)

    quality_runs_manifest: list[dict[str, Any]] = []
    for job in selected_jobs:
        out_dir = workspace / "track_q" / job["name"]
        comp_path = out_dir / "components.yaml"
        yaml_path = out_dir / f"{job['name']}.yaml"
        write_components_yaml(
            comp_path,
            natural_props=natural_props,
            uniform_props=uniform_props,
            ref_ckpt=ref_ckpt,
            **job["comp_kw"],
        )
        write_train_yaml(
            yaml_path,
            model_dir=model_dir,
            raw_dir=raw_dir,
            tokenized_dir=tokenized_dir,
            domains=domains,
            output_dir=out_dir,
            components_cfg=comp_path,
            component_name=job["component"],
            static_mix=job["static_mix"],
            init_props=job["init_props"],
            cutoff_len=cutoff_len,
            train_steps=q_steps,
            warmup_step=job["warmup_step"],
            update_step=job["update_step"],
            num_workers=tier_cfg["num_workers"],
        )
        outcome = run_dataflex_train(
            python_bin=sys.executable,
            project_root=project_root,
            train_yaml=yaml_path,
            gpus=args.gpus,
            nproc_per_node=nproc,
            extra_env={**job["env"], "DATAFLEX_SKIP_MODEL_SAVE": "0"},
            timeout_sec=args.timeout_sec,
            allow_failure=args.continue_on_error,
        )
        ppl_json = out_dir / "domain_ppl.json"
        if outcome["status"] == "OK":
            ckpt = resolve_checkpoint_dir(out_dir, q_steps)
            eval_ckpt(ckpt, ppl_json)
        quality_runs_manifest.append(
            {
                "name": job["name"],
                "description": job["description"],
                "output_dir": str(out_dir),
                "policy_dir": str(out_dir),
                "ppl_file": str(ppl_json),
                "equivalence_control": job["equivalence_control"],
                "status": outcome["status"],
                "error": outcome.get("error", ""),
            }
        )

    # Complete DoReMi Stage 3 Final Model if Stage-2 learned weights exist
    s2_opt_dir = workspace / "track_q" / "DoReMi_Stage2_P0P1_Opt"
    s2_ctrl_dir = workspace / "track_q" / "DoReMi_Stage2_Control"
    avg_src_dir = s2_opt_dir if (s2_opt_dir / "doremi_average_weights.json").is_file() else s2_ctrl_dir
    avg_weights_file = avg_src_dir / "doremi_average_weights.json"

    if run_stage3_explicit and avg_weights_file.is_file():
        learned_alpha = json.loads(avg_weights_file.read_text(encoding="utf-8"))["average_weights"]
        s3_dir = workspace / "track_q" / "DoReMi_Stage3_Final"
        s3_comp = s3_dir / "components.yaml"
        s3_yaml = s3_dir / "DoReMi_Stage3_Final.yaml"
        write_components_yaml(
            s3_comp,
            natural_props=learned_alpha,
            uniform_props=uniform_props,
            ref_ckpt=None,
        )
        write_train_yaml(
            s3_yaml,
            model_dir=model_dir,
            raw_dir=raw_dir,
            tokenized_dir=tokenized_dir,
            domains=domains,
            output_dir=s3_dir,
            components_cfg=s3_comp,
            component_name="static",
            static_mix=True,
            init_props=learned_alpha,
            cutoff_len=cutoff_len,
            train_steps=q_steps,
            warmup_step=0,
            update_step=0,
            num_workers=tier_cfg["num_workers"],
        )
        outcome = run_dataflex_train(
            python_bin=sys.executable,
            project_root=project_root,
            train_yaml=s3_yaml,
            gpus=args.gpus,
            nproc_per_node=nproc,
            extra_env={
                "DATAFLEX_FUSED_CE": "triton",
                "DATAFLEX_MIXTURE_ALLOCATION": "systematic_remainder",
                "DATAFLEX_SKIP_MODEL_SAVE": "0",
            },
            timeout_sec=args.timeout_sec,
            allow_failure=args.continue_on_error,
        )
        s3_ppl = s3_dir / "domain_ppl.json"
        if outcome["status"] == "OK":
            s3_ckpt = resolve_checkpoint_dir(s3_dir, q_steps)
            eval_ckpt(s3_ckpt, s3_ppl)
        quality_runs_manifest.append(
            {
                "name": "DoReMi_Stage3_Final",
                "description": f"Final model trained from scratch with Stage-2 learned ᾱ ({avg_src_dir.name})",
                "output_dir": str(s3_dir),
                "policy_dir": str(avg_src_dir),
                "ppl_file": str(s3_ppl),
                "equivalence_control": None,
                "status": outcome["status"],
                "error": outcome.get("error", ""),
            }
        )

    manifest_file = workspace / "ppl_eval_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "mode": "ppl",
                "tier": args.tier,
                "model": "Qwen2.5-0.5B (from scratch)",
                "cutoff_len": cutoff_len,
                "world_size": nproc,
                "domains": domains,
                "speed_runs": [],
                "quality_runs": quality_runs_manifest,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report_dir = workspace / "reports_ppl"
    subprocess.run(
        [
            sys.executable,
            str(eval_dir / "audit_non_degradation.py"),
            "--run-manifest",
            str(manifest_file),
            "--output-dir",
            str(report_dir),
            "--prefix",
            "ppl_eval",
        ],
        check=True,
    )
    print(f"\n[ppl_eval] COMPLETE! Standalone overall PPL & non-degradation reports at: {report_dir}")


if __name__ == "__main__":
    main()
