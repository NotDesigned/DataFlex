#!/usr/bin/env python3
"""PAI / ml-exp entrypoint for DataFlex decoupled per-step & overall PPL evaluation.

Automatically wires ``ml-exp`` directories (``STATE_DIR``, ``OUTPUT_DIR``, ``RESUME_DIR``),
auto-detects all GPUs assigned by PAI/Slurm, executes ``bench_step_pipeline.py`` or
``ppl_eval_pipeline.py``, and publishes verified artifacts (``summary.json``,
``eval_report.md``, ``eval_report.html``) into ``OUTPUT_DIR``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent


def _detect_gpu_csv() -> str:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and vis not in {"all", "void", "none"} and all(p.strip().isdigit() for p in vis.split(",") if p.strip()):
        # Inside container CUDA_VISIBLE_DEVICES may already remap to 0..N-1
        import torch

        n = max(1, torch.cuda.device_count())
        return ",".join(str(i) for i in range(n))
    import torch

    n = max(1, torch.cuda.device_count())
    return ",".join(str(i) for i in range(n))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["step", "ppl"], default="step")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER, help="Forwarded to bench_step or ppl_eval")
    args = parser.parse_args()

    state_dir = Path(os.environ.get("STATE_DIR", str(PROJECT_ROOT / "runs" / "mlexp_state"))).resolve()
    output_dir = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "runs" / "mlexp_output"))).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    workspace = state_dir / "workspace"
    restore = os.environ.get("RESUME_DIR")
    if restore and (Path(restore) / "workspace").is_dir() and not workspace.exists():
        shutil.copytree(Path(restore) / "workspace", workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    gpus = _detect_gpu_csv()
    forwarded = [a for a in args.extra_args if a != "--"]

    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).resolve().parent}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{PROJECT_ROOT / 'src'}:{EVAL_DIR}:{env.get('PYTHONPATH', '')}"
    env["HF_HOME"] = str(state_dir / "hf_cache")
    env["PYTHONUNBUFFERED"] = "1"

    script = EVAL_DIR / ("bench_step_pipeline.py" if args.mode == "step" else "ppl_eval_pipeline.py")
    cmd = [sys.executable, "-u", str(script), "--gpus", gpus, "--workspace", str(workspace), *forwarded]
    print(f"[mlexp_pai] Launching {args.mode} on GPUs={gpus}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)

    if args.mode == "step":
        rep_dir = workspace / "reports_step"
        prefix = "step_bench"
    else:
        rep_dir = workspace / "reports_ppl"
        prefix = "ppl_eval"

    shutil.copyfile(rep_dir / f"{prefix}_summary.json", output_dir / "summary.json")
    shutil.copyfile(rep_dir / f"{prefix}_report.md", output_dir / "eval_report.md")
    shutil.copyfile(rep_dir / f"{prefix}_report.html", output_dir / "eval_report.html")
    print(f"[mlexp_pai] Artifacts published to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
