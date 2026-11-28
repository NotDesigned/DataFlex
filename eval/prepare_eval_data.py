#!/usr/bin/env python3
"""Stage 0 of DataFlex Evaluation Protocol: deterministic disjoint train/val split & tokenization.

Creates leak-free per-domain train and held-out validation JSONL files, registers
``dataset_info.json``, computes natural domain proportions, and builds the
DataFlex tokenized domain snapshot once before timed/quality runs start.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported dataset structure in {path}")


def _extract_text(record: dict[str, Any]) -> str:
    for key in ("text", "content", "output", "instruction"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return json.dumps(record, ensure_ascii=False)


def prepare_disjoint_splits(
    *,
    source_dir: Path,
    domains: list[str],
    out_raw_dir: Path,
    val_ratio: float = 0.15,
    min_val_docs: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    src_info_path = source_dir / "dataset_info.json"
    if not src_info_path.is_file():
        raise FileNotFoundError(f"Missing dataset_info.json in {source_dir}")
    src_info = json.loads(src_info_path.read_text(encoding="utf-8"))

    out_raw_dir.mkdir(parents=True, exist_ok=True)
    out_dataset_info: dict[str, Any] = {}
    domain_stats: list[dict[str, Any]] = []

    for idx, domain in enumerate(domains):
        if domain not in src_info:
            raise KeyError(f"Domain '{domain}' not found in {src_info_path}")
        entry = src_info[domain]
        src_file = source_dir / entry["file_name"]
        records = _load_records(src_file)
        if len(records) < 4:
            raise ValueError(f"Domain '{domain}' has only {len(records)} records; need at least 4 for train/val split")

        rng = random.Random(seed + idx * 9973)
        indices = list(range(len(records)))
        rng.shuffle(indices)

        n_val = max(min_val_docs, int(round(len(records) * val_ratio)))
        n_val = min(n_val, max(1, len(records) // 3))
        val_set = set(indices[:n_val])

        train_rows = [{"text": _extract_text(records[i])} for i in range(len(records)) if i not in val_set]
        val_rows = [{"text": _extract_text(records[i])} for i in range(len(records)) if i in val_set]

        train_file = out_raw_dir / f"{domain}_train.jsonl"
        val_file = out_raw_dir / f"{domain}_val.jsonl"
        with train_file.open("w", encoding="utf-8") as ft:
            for r in train_rows:
                ft.write(json.dumps(r, ensure_ascii=False) + "\n")
        with val_file.open("w", encoding="utf-8") as fv:
            for r in val_rows:
                fv.write(json.dumps(r, ensure_ascii=False) + "\n")

        train_name = f"{domain}"
        val_name = f"{domain}_val"
        out_dataset_info[train_name] = {"file_name": train_file.name, "columns": {"prompt": "text"}}
        out_dataset_info[val_name] = {"file_name": val_file.name, "columns": {"prompt": "text"}}

        train_chars = sum(len(r["text"]) for r in train_rows)
        val_chars = sum(len(r["text"]) for r in val_rows)
        domain_stats.append(
            {
                "domain": domain,
                "source_docs": len(records),
                "train_docs": len(train_rows),
                "val_docs": len(val_rows),
                "train_chars": train_chars,
                "val_chars": val_chars,
                "train_file": str(train_file),
                "val_file": str(val_file),
                "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest()[:16],
                "val_sha256": hashlib.sha256(val_file.read_bytes()).hexdigest()[:16],
            }
        )

    (out_raw_dir / "dataset_info.json").write_text(
        json.dumps(out_dataset_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    total_chars = sum(max(1, d["train_chars"]) for d in domain_stats)
    natural_proportions = [max(1, d["train_chars"]) / total_chars for d in domain_stats]
    uniform_proportions = [1.0 / len(domains)] * len(domains)

    return {
        "domains": domains,
        "seed": seed,
        "val_ratio": val_ratio,
        "domain_stats": domain_stats,
        "natural_proportions": natural_proportions,
        "uniform_proportions": uniform_proportions,
    }


def build_tokenized_snapshot(
    *,
    python_bin: str,
    project_root: Path,
    model_dir: Path,
    raw_dir: Path,
    tokenized_dir: Path,
    domains: list[str],
    cutoff_len: int,
    seed: int = 42,
) -> dict[str, Any]:
    manifest_file = tokenized_dir / "dataflex_tokenized.json"
    if not manifest_file.is_file():
        tokenized_dir.mkdir(parents=True, exist_ok=True)
        cfg_dir = tokenized_dir.parent / "_tokenize_tmp"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = cfg_dir / "tokenize_only.yaml"
        props = [1.0 / len(domains)] * len(domains)
        cfg_text = "\n".join(
            [
                f"model_name_or_path: {model_dir}",
                "trust_remote_code: true",
                "train_from_scratch: true",
                "stage: pt",
                "do_train: false",
                "do_eval: false",
                "finetuning_type: full",
                f"dataset: {','.join(domains)}",
                f"dataset_dir: {raw_dir}",
                f"tokenized_path: {tokenized_dir}",
                "data_shared_file_system: true",
                "template: qwen",
                f"cutoff_len: {cutoff_len}",
                "packing: true",
                "preprocessing_num_workers: 1",
                "preprocessing_batch_size: 1000",
                f"seed: {seed}",
                f"output_dir: {cfg_dir / 'out'}",
                "per_device_train_batch_size: 1",
                "gradient_accumulation_steps: 1",
                "train_step: 0",
                "num_train_epochs: 0.0",
                "bf16: false",
                "use_cpu: true",
                "train_type: dynamic_mix",
                "static_mix: true",
                "mixture_sample_rule: mixture",
                f"init_mixture_proportions: {json.dumps(props)}",
                "overwrite_output_dir: true",
                "report_to: none",
            ]
        )
        cfg_path.write_text(cfg_text + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["PATH"] = f"{Path(python_bin).resolve().parent}:{env.get('PATH', '')}"
        env["PYTHONPATH"] = f"{project_root / 'src'}:{env.get('PYTHONPATH', '')}"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["FORCE_TORCHRUN"] = "0"
        cmd = [
            python_bin,
            "-c",
            "import sys; from dataflex.cli import main; main()",
            "train",
            str(cfg_path),
        ]
        subprocess.run(cmd, env=env, check=True)

    tok_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    sizes = tok_manifest.get("sizes", [])
    total_seqs = max(1, sum(sizes))
    packed_proportions = [s / total_seqs for s in sizes] if sizes else [1.0 / len(domains)] * len(domains)
    return {
        "tokenized_path": str(tokenized_dir),
        "tokenized_sizes": sizes,
        "packed_natural_proportions": packed_proportions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare disjoint train/val splits and tokenized snapshot.")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--domains", type=str, default="wiki_demo,c4_demo")
    parser.add_argument("--cutoff-len", type=int, default=2048)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    raw_dir = args.workspace / "raw_disjoint"
    tok_dir = args.workspace / "tokenized" / f"disjoint-c{args.cutoff_len}-s{args.seed}"

    split_meta = prepare_disjoint_splits(
        source_dir=args.source_dir,
        domains=domains,
        out_raw_dir=raw_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    tok_meta = build_tokenized_snapshot(
        python_bin=sys.executable,
        project_root=args.project_root,
        model_dir=args.model_dir,
        raw_dir=raw_dir,
        tokenized_dir=tok_dir,
        domains=domains,
        cutoff_len=args.cutoff_len,
        seed=args.seed,
    )
    manifest = {**split_meta, **tok_meta, "cutoff_len": args.cutoff_len, "raw_dir": str(raw_dir)}
    out_manifest = args.workspace / "eval_data_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[prepare_eval_data] manifest written to {out_manifest}")


if __name__ == "__main__":
    main()
