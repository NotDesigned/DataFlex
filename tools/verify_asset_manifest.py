#!/usr/bin/env python3
"""Verify that an OSS/CPFS asset tree matches a generated manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--no-hash", action="store_true", help="Only check paths and sizes")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    failures: list[str] = []
    listed = set()
    for item in manifest.get("files", []):
        rel = item["path"]
        listed.add(rel)
        path = root / rel
        if not path.is_file():
            failures.append(f"missing: {rel}")
            continue
        if path.stat().st_size != item["bytes"]:
            failures.append(f"size: {rel} expected={item['bytes']} actual={path.stat().st_size}")
            continue
        if not args.no_hash and "sha256" in item:
            actual = sha256_file(path)
            if actual != item["sha256"]:
                failures.append(f"sha256: {rel} expected={item['sha256']} actual={actual}")

    if failures:
        print("asset verification failed:")
        print("\n".join(f"- {failure}" for failure in failures))
        raise SystemExit(1)

    print(json.dumps({
        "verified": True,
        "manifest": str(args.manifest.resolve()),
        "files": len(listed),
        "content_fingerprint": manifest.get("content_fingerprint"),
    }, indent=2))


if __name__ == "__main__":
    main()
