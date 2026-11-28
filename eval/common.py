#!/usr/bin/env python3
"""Shared configuration, data preparation, and isolated execution utilities for DataFlex Eval."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml


TIER_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "cutoff_len": 512,
        "speed_steps": 12,
        "speed_warmup": 4,
        "speed_rounds": 1,
        "odm_window": 4,
        "doremi_plan_window": "4",
        "quality_steps": 16,
        "quality_warmup": 4,
        "quality_update": 4,
        "ref_steps": 10,
        "num_workers": 2,
    },
    "standard": {
        "cutoff_len": 2048,
        "speed_steps": 100,
        "speed_warmup": 20,
        "speed_rounds": 3,
        "odm_window": 10,
        "doremi_plan_window": "10",
        "quality_steps": 200,
        "quality_warmup": 10,
        "quality_update": 10,
        "ref_steps": 100,
        "num_workers": 4,
    },
    "full": {
        "cutoff_len": 2048,
        "speed_steps": 100,
        "speed_warmup": 20,
        "speed_rounds": 3,
        "odm_window": 10,
        "doremi_plan_window": "10",
        "quality_steps": 1000,
        "quality_warmup": 20,
        "quality_update": 10,
        "ref_steps": 500,
        "num_workers": 4,
    },
}

CLEAN_ENV_KEYS = (
    "DATAFLEX_REUSE_MIXTURE_LOADER",
    "DATAFLEX_ODM_FORWARD_PREFETCH",
    "DATAFLEX_DOREMI_FORWARD_PREFETCH",
    "DATAFLEX_DOREMI_PLAN_STEPS",
    "DATAFLEX_DOREMI_REFERENCE_DTYPE",
    "DATAFLEX_DOREMI_INFERENCE_MODE",
    "DATAFLEX_DOREMI_COMPILE_REFERENCE",
    "DATAFLEX_ODM_FEEDBACK_MODE",
    "DATAFLEX_ADO_SOLVER",
    "DATAFLEX_ADO_COLLECTION",
    "DATAFLEX_STREAMING_MIXTURE",
    "DATAFLEX_MIXTURE_ALLOCATION",
    "DATAFLEX_FUSED_CE",
    "DATAFLEX_EMPTY_CACHE_ON_UPDATE",
    "DATAFLEX_BUFFER_WEIGHT_LOGS",
    "DATAFLEX_SKIP_MODEL_SAVE",
    "DATAFLEX_BENCHMARK_WARMUP_STEPS",
    "DATAFLEX_BENCHMARK_SEQUENCE_LENGTH",
)


def ensure_eval_data(
    *,
    python_bin: str,
    project_root: Path,
    eval_dir: Path,
    workspace: Path,
    source_dir: Path,
    model_dir: Path,
    domains: list[str],
    cutoff_len: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Idempotently prepare leak-free train/val splits and tokenized snapshot."""
    manifest_path = workspace / "eval_data_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        tok_manifest = Path(existing.get("tokenized_path", "")) / "dataflex_tokenized.json"
        if (
            existing.get("domains") == domains
            and int(existing.get("cutoff_len", -1)) == int(cutoff_len)
            and tok_manifest.is_file()
        ):
            return existing

    subprocess.run(
        [
            python_bin,
            str(eval_dir / "prepare_eval_data.py"),
            "--project-root",
            str(project_root),
            "--workspace",
            str(workspace),
            "--source-dir",
            str(source_dir),
            "--model-dir",
            str(model_dir),
            "--domains",
            ",".join(domains),
            "--cutoff-len",
            str(cutoff_len),
            "--seed",
            str(seed),
        ],
        check=True,
    )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def ensure_synthetic_ref_checkpoint(*, model_dir: Path, target_dir: Path, seed: int = 42) -> Path:
    """Materialize a deterministic scratch Reference checkpoint in ~1-2s for step benchmarks.

    Per-step throughput, latency, and GPU VRAM depend only on tensor shapes, dtypes,
    and execution paths—not on whether the frozen reference weights were pre-trained.
    """
    if (target_dir / "model.safetensors").is_file() or (target_dir / "pytorch_model.bin").is_file():
        return target_dir

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    print(f"[step_bench] Materializing synthetic reference model at {target_dir} (no pre-training wait)...")
    target_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.save_pretrained(str(target_dir))
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tok.save_pretrained(str(target_dir))
    return target_dir


def resolve_checkpoint_dir(output_dir: Path, steps: int | None = None) -> Path:
    if (output_dir / "model.safetensors").is_file() or (output_dir / "pytorch_model.bin").is_file():
        return output_dir
    if steps is not None and (output_dir / f"checkpoint-{steps}").is_dir():
        return output_dir / f"checkpoint-{steps}"
    ckpts = sorted(output_dir.glob("checkpoint-*"))
    if ckpts:
        return ckpts[-1]
    raise FileNotFoundError(f"No model checkpoint found under {output_dir}")


def write_components_yaml(
    path: Path,
    *,
    natural_props: list[float],
    uniform_props: list[float],
    ref_ckpt: Path | None,
    doremi_timing: str = "same_step",
    doremi_reuse_loss: bool = True,
    doremi_ref_dtype: str = "auto",
    doremi_inf_mode: bool = True,
    odm_warmup: int = 2,
    odm_feedback_mode: str = "last_batch",
    odm_sync_policy: bool = True,
    ado_warmup: int = 4,
    ado_ignore_steps: int = 1,
    ado_solver_backend: str = "gpu_batched",
    ado_collection_mode: str = "gpu_window",
    ado_sync_policy: bool = True,
) -> None:
    payload = {
        "mixers": {
            "static": {"name": "static", "params": {"proportions": natural_props}},
            "odm": {
                "name": "odm",
                "params": {
                    "alpha": 0.9,
                    "warmup_steps": odm_warmup,
                    "reward_scale": 1.0,
                    "min_exploration_rate": 0.03,
                    "initial_proportions": uniform_props,
                    "sync_policy": bool(odm_sync_policy),
                    "feedback_mode": odm_feedback_mode,
                },
            },
            "ado": {
                "name": "ado",
                "params": {
                    "warmup_steps": int(ado_warmup),
                    "ignore_steps": int(ado_ignore_steps),
                    "min_prob": 0.01,
                    "gamma_history": 0.9,
                    "rho_policy": 0.1,
                    "prior_mode": "empirical",
                    "initial_proportions": natural_props,
                    "solver_backend": ado_solver_backend,
                    "step_collection_mode": ado_collection_mode,
                    "sync_policy": bool(ado_sync_policy),
                },
            },
            "doremi": {
                "name": "doremi",
                "params": {
                    "reference_model_path": str(ref_ckpt) if ref_ckpt else "",
                    "reweight_eta": 0.5,
                    "reweight_eps": 0.01,
                    "scoring_timing": doremi_timing,
                    "reuse_proxy_loss": bool(doremi_reuse_loss),
                    "reference_dtype": doremi_ref_dtype,
                    "use_inference_mode": bool(doremi_inf_mode),
                },
            },
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_train_yaml(
    path: Path,
    *,
    model_dir: Path,
    raw_dir: Path,
    tokenized_dir: Path,
    domains: list[str],
    output_dir: Path,
    components_cfg: Path,
    component_name: str,
    static_mix: bool,
    init_props: list[float],
    cutoff_len: int,
    train_steps: int,
    warmup_step: int,
    update_step: int,
    num_workers: int,
    per_device_batch_size: int = 1,
    grad_accum_steps: int = 1,
    seed: int = 42,
) -> None:
    """Write PT training YAML.

    ``save_strategy: no`` avoids duplicate intermediate checkpoints because
    ``run_pt`` calls ``trainer.save_model()`` once at the end of training
    whenever ``DATAFLEX_SKIP_MODEL_SAVE=0``.
    """
    cfg = {
        "model_name_or_path": str(model_dir),
        "trust_remote_code": True,
        "train_from_scratch": True,
        "stage": "pt",
        "do_train": True,
        "finetuning_type": "full",
        "dataset": ",".join(domains),
        "dataset_dir": str(raw_dir),
        "tokenized_path": str(tokenized_dir),
        "data_shared_file_system": True,
        "template": "qwen",
        "cutoff_len": int(cutoff_len),
        "packing": True,
        "overwrite_cache": False,
        "preprocessing_num_workers": 1,
        "preprocessing_batch_size": 1000,
        "dataloader_num_workers": int(num_workers),
        "dataloader_pin_memory": True,
        "dataloader_persistent_workers": bool(num_workers > 0),
        "seed": int(seed),
        "output_dir": str(output_dir),
        "logging_steps": max(1, min(10, train_steps // 4)),
        "save_strategy": "no",
        "save_only_model": True,
        "save_on_each_node": False,
        "overwrite_output_dir": True,
        "report_to": "none",
        "per_device_train_batch_size": int(per_device_batch_size),
        "gradient_accumulation_steps": int(grad_accum_steps),
        "learning_rate": 5.0e-5,
        "num_train_epochs": 1.0,
        "train_step": int(train_steps),
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "bf16": True,
        "tf32": True,
        "ddp_find_unused_parameters": False,
        "ddp_timeout": 180000000,
        "train_type": "dynamic_mix",
        "components_cfg_file": str(components_cfg),
        "component_name": component_name,
        "static_mix": bool(static_mix),
        "mixture_sample_rule": "mixture",
        "init_mixture_proportions": [float(x) for x in init_props],
        "warmup_step": int(warmup_step),
        "update_step": int(update_step),
        "update_times": -1,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def run_dataflex_train(
    *,
    python_bin: str,
    project_root: Path,
    train_yaml: Path,
    gpus: str,
    nproc_per_node: int,
    extra_env: dict[str, str],
    log_path: Path | None = None,
    timeout_sec: int | None = None,
    allow_failure: bool = False,
) -> dict[str, Any]:
    """Run one isolated DataFlex job and optionally classify OOM / TIMEOUT / FAILED."""
    env = os.environ.copy()
    env["PATH"] = f"{Path(python_bin).resolve().parent}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{project_root / 'src'}:{env.get('PYTHONPATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["NPROC_PER_NODE"] = str(nproc_per_node)
    env["NNODES"] = env.get("NNODES", "1")
    env["MASTER_PORT"] = str(random.randint(21000, 28999))
    env["FORCE_TORCHRUN"] = "1" if nproc_per_node > 1 else "0"

    for key in CLEAN_ENV_KEYS:
        env.pop(key, None)
    env.update(extra_env)

    cmd = [
        python_bin,
        "-c",
        "import sys; from dataflex.cli import main; main()",
        "train",
        str(train_yaml),
    ]
    print(f"\n[dataflex_eval] >>> Running {train_yaml.stem} on GPUs={gpus} (world={nproc_per_node})")
    t0 = time.perf_counter()
    log_file = log_path or (train_yaml.parent / "run_stdout.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        with log_file.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
                check=False,
            )
        wall_s = time.perf_counter() - t0
        if proc.returncode == 0:
            print(f"[dataflex_eval] <<< OK {train_yaml.stem} ({wall_s:.1f}s)")
            return {"status": "OK", "returncode": 0, "wall_seconds": wall_s, "log_file": str(log_file)}

        tail_text = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        is_oom = "OutOfMemoryError" in tail_text or "CUDA out of memory" in tail_text
        status = "OOM" if is_oom else "FAILED"
        print(f"[dataflex_eval] <<< {status} {train_yaml.stem} (rc={proc.returncode}, {wall_s:.1f}s)")
        if not allow_failure:
            raise RuntimeError(f"Job {train_yaml.stem} failed ({status}):\n{tail_text}")
        return {
            "status": status,
            "returncode": proc.returncode,
            "wall_seconds": wall_s,
            "log_file": str(log_file),
            "error": tail_text[-600:],
        }
    except subprocess.TimeoutExpired:
        wall_s = time.perf_counter() - t0
        print(f"[dataflex_eval] <<< TIMEOUT {train_yaml.stem} after {wall_s:.1f}s")
        if not allow_failure:
            raise
        return {
            "status": "TIMEOUT",
            "returncode": -9,
            "wall_seconds": wall_s,
            "log_file": str(log_file),
            "error": f"Exceeded timeout of {timeout_sec}s",
        }
