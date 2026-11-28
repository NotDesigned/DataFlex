#!/usr/bin/env python3
"""Export only the config/tokenizer files needed for random initialization.

LlamaFactory's ``train_from_scratch: true`` uses ``config.json`` and the
tokenizer but ignores pretrained weights.  Keeping the weights out of the
published init directory makes an accidental continued-pretraining run much
harder to trigger.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REQUIRED = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
}
OPTIONAL = {
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise SystemExit(f"source does not exist or is not a directory: {source}")
    missing = sorted(name for name in REQUIRED if not (source / name).is_file())
    if missing:
        raise SystemExit(f"source is missing tokenizer/config files: {', '.join(missing)}")

    output.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in sorted(REQUIRED | OPTIONAL):
        src = source / name
        if src.is_file():
            shutil.copy2(src, output / name)
            copied.append(name)

    print(f"exported {len(copied)} init files to {output}")
    print("weights intentionally omitted: model.safetensors, pytorch_model*.bin")


if __name__ == "__main__":
    main()
