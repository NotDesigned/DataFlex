#!/usr/bin/env python3
"""Create a content-addressed manifest for an OSS/CPFS training asset tree.

The manifest is intentionally independent of the cloud provider.  It records
relative paths, sizes and SHA-256 digests so an OSS copy and a CPFS copy can be
checked before a multi-node run starts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DOMAINS = [
    "common_crawl",
    "c4",
    "stackexchange",
    "wikipedia",
    "github",
    "arxiv",
    "book",
]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def count_jsonl_records(path: Path) -> int | None:
    if path.suffix != ".jsonl":
        return None
    records = 0
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                records += 1
    return records


def classify(rel: Path) -> dict[str, Any]:
    parts = rel.parts
    if len(parts) >= 2 and parts[0] == "raw" and parts[1] in DOMAINS:
        return {"role": "raw", "domain": parts[1]}
    if parts and parts[0] == "tokenized":
        return {"role": "tokenized"}
    if parts and parts[0] == "models":
        return {"role": "model"}
    if parts and parts[0] == "checkpoints":
        return {"role": "checkpoint"}
    if parts and parts[0] == "results":
        return {"role": "result"}
    return {"role": "metadata"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path, help="Asset tree to scan")
    parser.add_argument("--output", required=True, type=Path, help="Manifest JSON path")
    parser.add_argument("--data-version", default="slimpajama-100b-v1")
    parser.add_argument("--tokenizer", default="Qwen2.5-0.5B")
    parser.add_argument("--cutoff-len", type=int, default=2048)
    parser.add_argument("--no-sha256", action="store_true", help="Only for a quick inventory")
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        raise SystemExit(f"asset root does not exist or is not a directory: {root}")

    files: list[dict[str, Any]] = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.resolve() == output:
            continue
        rel = path.relative_to(root)
        stat = path.stat()
        entry = {
            "path": rel.as_posix(),
            "bytes": stat.st_size,
            **classify(rel),
        }
        if not args.no_sha256:
            entry["sha256"] = sha256_file(path)
        records = count_jsonl_records(path)
        if records is not None:
            entry["records"] = records
        files.append(entry)
        total_bytes += stat.st_size

    fingerprint_input = [
        {key: item[key] for key in ("path", "bytes", "sha256") if key in item}
        for item in files
    ]
    content_fingerprint = hashlib.sha256(
        json.dumps(fingerprint_input, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    manifest = {
        "schema_version": "dataflex-assets-v1",
        "data_version": args.data_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root_name": root.name,
        "dataset_order": [f"slimpajama_{domain}" for domain in DOMAINS],
        "tokenizer": args.tokenizer,
        "cutoff_len": args.cutoff_len,
        "total_bytes": total_bytes,
        "content_fingerprint": content_fingerprint,
        "files": files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(output),
        "files": len(files),
        "total_bytes": total_bytes,
        "content_fingerprint": content_fingerprint,
    }, indent=2))


if __name__ == "__main__":
    main()
