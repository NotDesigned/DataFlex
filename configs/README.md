# DataFlex ODM/DoReMi smoke runs

This directory contains runnable local configurations for Qwen2.5-0.5B (494,032,768 parameters) on the bundled `wiki_demo` and `c4_demo` PT datasets. The configs now set `train_from_scratch: true`, matching the DataFlow paper baseline. The existing checkpoints under `runs/` were produced before that flag was added and must be regenerated before using them as a paper reference.

From `DataFlex/`:

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/dataflex-cli train configs/odm_qwen25_0.5b.yaml
CUDA_VISIBLE_DEVICES=1 .venv/bin/dataflex-cli train configs/doremi_step1_qwen25_0.5b.yaml
CUDA_VISIBLE_DEVICES=1 .venv/bin/dataflex-cli train configs/doremi_step2_qwen25_0.5b.yaml
CUDA_VISIBLE_DEVICES=1 .venv/bin/dataflex-cli train configs/doremi_step3_qwen25_0.5b.yaml
```

DoReMi Step 1 writes the reference checkpoint used by `configs/components_smoke.yaml`; Step 2 writes `doremi_weights.jsonl` and `doremi_average_weights.json` for Step 3.
