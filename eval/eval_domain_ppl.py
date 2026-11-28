#!/usr/bin/env python3
"""Held-out multi-domain validation NLL / Perplexity & optional lm-eval evaluator.

Evaluates a saved CausalLM checkpoint on the disjoint ``*_val.jsonl`` splits
produced by ``prepare_eval_data.py``, reporting exact token-weighted NLL and
Perplexity per domain, Macro-Average PPL, Worst-Domain (Minimax) PPL, and
Micro-Average PPL.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataflex.utils.fused_loss import causal_per_token_loss


def _pack_validation_sequences(
    texts: list[str],
    tokenizer,
    cutoff_len: int,
) -> list[list[int]]:
    eos_id = tokenizer.eos_token_id
    token_buffer: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if eos_id is not None:
            ids.append(int(eos_id))
        token_buffer.extend(ids)

    sequences: list[list[int]] = []
    # Full packed blocks first; keep final partial block (>= 2 tokens) so small
    # validation splits never evaluate on zero sequences.
    for offset in range(0, len(token_buffer), cutoff_len):
        chunk = token_buffer[offset : offset + cutoff_len]
        if len(chunk) >= 2:
            sequences.append(chunk)
    return sequences


def evaluate_checkpoint_domains(
    *,
    checkpoint_dir: Path,
    tokenizer_dir: Path,
    data_manifest_path: Path,
    batch_size: int = 4,
    device_str: str = "auto",
    dtype_str: str = "bf16",
) -> dict[str, Any]:
    manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    cutoff_len = int(manifest["cutoff_len"])
    domain_stats = manifest["domain_stats"]

    if device_str == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if device.type == "cuda" and dtype_str == "bf16":
        dtype = torch.bfloat16
    elif device.type == "cuda" and dtype_str == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    tok_src = checkpoint_dir if (checkpoint_dir / "tokenizer_config.json").is_file() else tokenizer_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint_dir),
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    per_domain: dict[str, dict[str, Any]] = {}
    total_nll_sum = 0.0
    total_valid_tokens = 0

    with torch.inference_mode():
        for entry in domain_stats:
            domain = entry["domain"]
            val_path = Path(entry["val_file"])
            texts = [
                json.loads(line)["text"]
                for line in val_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            seqs = _pack_validation_sequences(texts, tokenizer, cutoff_len=cutoff_len)
            if not seqs:
                raise RuntimeError(f"Validation split for domain '{domain}' produced 0 token sequences")

            domain_nll_sum = 0.0
            domain_tokens = 0
            for i in range(0, len(seqs), batch_size):
                batch_seqs = seqs[i : i + batch_size]
                max_len = max(len(s) for s in batch_seqs)
                input_ids = torch.full((len(batch_seqs), max_len), int(pad_id), dtype=torch.long, device=device)
                labels = torch.full((len(batch_seqs), max_len), -100, dtype=torch.long, device=device)
                attention_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long, device=device)
                for r_idx, seq in enumerate(batch_seqs):
                    seq_t = torch.tensor(seq, dtype=torch.long, device=device)
                    input_ids[r_idx, : len(seq)] = seq_t
                    labels[r_idx, : len(seq)] = seq_t
                    attention_mask[r_idx, : len(seq)] = 1

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                tok_loss, valid_mask = causal_per_token_loss(outputs.logits, labels)
                domain_nll_sum += float((tok_loss * valid_mask).double().sum().item())
                domain_tokens += int(valid_mask.sum().item())

            mean_nll = domain_nll_sum / max(1, domain_tokens)
            ppl = math.exp(min(mean_nll, 50.0))
            per_domain[domain] = {
                "sequences": len(seqs),
                "valid_tokens": domain_tokens,
                "nll": mean_nll,
                "ppl": ppl,
            }
            total_nll_sum += domain_nll_sum
            total_valid_tokens += domain_tokens

    elapsed = time.perf_counter() - t0
    ppls = [v["ppl"] for v in per_domain.values()]
    nlls = [v["nll"] for v in per_domain.values()]
    micro_nll = total_nll_sum / max(1, total_valid_tokens)
    worst_domain = max(per_domain.items(), key=lambda kv: kv[1]["ppl"])[0]

    return {
        "checkpoint": str(checkpoint_dir),
        "device": str(device),
        "dtype": str(dtype),
        "eval_seconds": elapsed,
        "macro_nll": sum(nlls) / len(nlls),
        "macro_ppl": sum(ppls) / len(ppls),
        "micro_nll": micro_nll,
        "micro_ppl": math.exp(min(micro_nll, 50.0)),
        "worst_domain": worst_domain,
        "worst_domain_ppl": max(ppls),
        "per_domain": per_domain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out per-domain PPL and optional lm-eval.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--run-lm-eval", action="store_true")
    parser.add_argument("--lm-eval-tasks", type=str, default="arc_easy,arc_challenge,hellaswag,winogrande,mmlu")
    args = parser.parse_args()

    result = evaluate_checkpoint_domains(
        checkpoint_dir=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        data_manifest_path=args.data_manifest,
        batch_size=args.batch_size,
        device_str=args.device,
        dtype_str=args.dtype,
    )

    if args.run_lm_eval:
        lm_out = args.output.parent / "lm_eval"
        lm_out.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "lm_eval",
                "--model",
                "hf",
                "--model_args",
                f"pretrained={args.checkpoint},trust_remote_code=True,dtype=bfloat16",
                "--tasks",
                args.lm_eval_tasks,
                "--batch_size",
                "auto",
                "--output_path",
                str(lm_out),
            ],
            check=True,
        )
        result["lm_eval_output_dir"] = str(lm_out)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[eval_domain_ppl] {args.checkpoint.name}: macro_ppl={result['macro_ppl']:.3f} "
        f"worst_ppl={result['worst_domain_ppl']:.3f} ({result['worst_domain']})"
    )


if __name__ == "__main__":
    main()
