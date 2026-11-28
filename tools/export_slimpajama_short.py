#!/usr/bin/env python3
"""Export a pinned, small seven-domain input for short speed measurements."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer


SOURCE_REPO = "iankur/SlimPajama-100M"
SOURCE_REVISION = "d23efbee7356c0a23cb31038619d951b1dc213a8"
SOURCE_FILE = "data/train-00000-of-00001.parquet"
SOURCE_SHA256 = "eaa845f9506289c2b573507bf890d98d1253413a8ae3bc95ad1d8f25230bc098"
DOMAINS = [
    ("common_crawl", "RedPajamaCommonCrawl"),
    ("c4", "RedPajamaC4"),
    ("stackexchange", "RedPajamaStackExchange"),
    ("wikipedia", "RedPajamaWikipedia"),
    ("github", "RedPajamaGithub"),
    ("arxiv", "RedPajamaArXiv"),
    ("book", "RedPajamaBook"),
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens-per-domain", type=int, default=65536)
    parser.add_argument("--cutoff-len", type=int, default=2048)
    parser.add_argument("--preprocessing-batch-size", type=int, default=1000)
    parser.add_argument("--eos-token", default="<|im_end|>")
    args = parser.parse_args()
    if min(args.tokens_per_domain, args.cutoff_len, args.preprocessing_batch_size) <= 0:
        parser.error("token counts and batch size must be positive")
    if sha256(args.source) != SOURCE_SHA256:
        raise SystemExit("source checksum differs from the pinned public asset")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("output exists and is nonempty; choose a fresh version directory")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    eos_ids = tokenizer.encode(args.eos_token, add_special_tokens=False)
    if len(eos_ids) != 1:
        raise SystemExit("expected a single Qwen EOS token")
    source_names = {source: domain for domain, source in DOMAINS}
    rows = {domain: [] for domain, _ in DOMAINS}
    token_counts = {domain: 0 for domain, _ in DOMAINS}
    row_id = 0
    for batch in pq.ParquetFile(args.source).iter_batches(batch_size=512, columns=["text", "meta"]):
        for row in batch.to_pylist():
            domain = source_names.get(row["meta"]["redpajama_set_name"])
            if domain is not None and token_counts[domain] < args.tokens_per_domain:
                # Match LlamaFactory PT's text + template-adjusted EOS path.
                size = len(tokenizer.encode(row["text"] + args.eos_token, add_special_tokens=False))
                rows[domain].append({"text": row["text"], "meta": row["meta"], "source_row": row_id,
                                     "qwen_tokens_with_eos": size})
                token_counts[domain] += size
            row_id += 1
            if all(count >= args.tokens_per_domain for count in token_counts.values()):
                break
        if all(count >= args.tokens_per_domain for count in token_counts.values()):
            break
    missing = [name for name, count in token_counts.items() if count < args.tokens_per_domain]
    if missing:
        raise SystemExit(f"insufficient source documents for target: {missing}")

    raw = args.output / "raw"
    raw.mkdir(parents=True)
    domains = []
    registration = {}
    for name, source_name in DOMAINS:
        path = raw / f"{name}.jsonl"
        with path.open("w") as handle:
            for row in rows[name]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        packed_tokens = sum(
            sum(row["qwen_tokens_with_eos"] for row in rows[name][start:start + args.preprocessing_batch_size])
            // args.cutoff_len * args.cutoff_len
            for start in range(0, len(rows[name]), args.preprocessing_batch_size)
        )
        registration[f"slimpajama_{name}"] = {"file_name": path.name, "columns": {"prompt": "text"}}
        domains.append({"name": name, "source_label": source_name, "documents": len(rows[name]),
                        "tokens_with_eos": token_counts[name], "packed_tokens": packed_tokens,
                        "packed_sequences": packed_tokens // args.cutoff_len,
                        "valid_next_token_targets": packed_tokens // args.cutoff_len * (args.cutoff_len - 1),
                        "file": str(path.relative_to(args.output)), "bytes": path.stat().st_size,
                        "sha256": sha256(path), "source_rows": [r["source_row"] for r in rows[name]]})
    total = sum(domain["packed_tokens"] for domain in domains)
    for domain in domains:
        domain["natural_proportion_of_export"] = domain["packed_tokens"] / total
    (raw / "dataset_info.json").write_text(json.dumps(registration, indent=2) + "\n")
    tokenizer_files = {p.name: sha256(p) for p in args.tokenizer.iterdir()
                       if p.is_file() and p.name in {"config.json", "tokenizer.json", "tokenizer_config.json",
                                                    "vocab.json", "merges.txt"}}
    manifest = {
        "purpose": "short seven-domain performance input; not the paper's 100B-token sample",
        "source": {"repository": SOURCE_REPO, "revision": SOURCE_REVISION, "file": SOURCE_FILE,
                   "sha256": SOURCE_SHA256, "bytes": args.source.stat().st_size},
        "selection": {"method": "first whole documents per domain in pinned source row order",
                      "target_tokens_with_eos_per_domain": args.tokens_per_domain,
                      "source_rows_scanned": row_id},
        "tokenizer": {"source": str(args.tokenizer), "files_sha256": tokenizer_files,
                      "add_special_tokens": False, "eos_token": args.eos_token, "eos_token_id": eos_ids[0]},
        "packing": {"cutoff_len": args.cutoff_len, "preprocessing_batch_size": args.preprocessing_batch_size,
                    "preprocessing_num_workers": 1, "rule": "concatenate text+EOS within preprocessing batch; drop tail"},
        "dataset_order": list(registration), "domains": domains, "total_packed_tokens": total,
        "natural_proportions_of_export": [domain["natural_proportion_of_export"] for domain in domains],
        "limitations": ["balanced per-domain export; proportions describe this export, not original corpus",
                        "repeat sampling for timing is not full-corpus IO or model-quality evidence"],
        "export_script_sha256": sha256(Path(__file__)),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "total_packed_tokens": total,
                      "natural_proportions": manifest["natural_proportions_of_export"],
                      "domains": [{k: domain[k] for k in ("name", "documents", "tokens_with_eos", "packed_tokens")}
                                  for domain in domains]}, indent=2))


if __name__ == "__main__":
    main()
