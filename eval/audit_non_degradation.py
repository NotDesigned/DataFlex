#!/usr/bin/env python3
"""Statistical Aggregation, Non-Degradation Gate Audit & Report Builder for DataFlex Eval.

Works for:
  - Module S standalone (Per-step speed, CUDA Event p50/p95/boundary latency, & GPU VRAM)
  - Module Q standalone (Overall held-out domain PPL, DoReMi 3-stage quality, & Q1 gates)
  - Unified S + Q mode
Gracefully renders ``OOM`` / ``TIMEOUT`` / ``FAILED`` rows when heavy unoptimized variants
cannot complete on constrained hardware.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _jsd(p: list[float], q: list[float]) -> float:
    eps = 1e-12
    p_arr = [max(float(x), eps) for x in p]
    q_arr = [max(float(x), eps) for x in q]
    sp, sq = sum(p_arr), sum(q_arr)
    p_arr = [x / sp for x in p_arr]
    q_arr = [x / sq for x in q_arr]
    m = [0.5 * (a + b) for a, b in zip(p_arr, q_arr)]
    kl_pm = sum(a * math.log(a / c) for a, c in zip(p_arr, m))
    kl_qm = sum(b * math.log(b / c) for b, c in zip(q_arr, m))
    return 0.5 * (kl_pm + kl_qm)


def _cosine(p: list[float], q: list[float]) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(p, q))
    np_ = math.sqrt(sum(float(a) ** 2 for a in p))
    nq_ = math.sqrt(sum(float(b) ** 2 for b in q))
    return dot / max(np_ * nq_, 1e-12)


def _entropy(p: list[float]) -> float:
    eps = 1e-12
    arr = [max(float(x), eps) for x in p]
    s = sum(arr)
    arr = [x / s for x in arr]
    return -sum(x * math.log(x) for x in arr)


def _load_policy_trajectory(run_dir: Path) -> dict[str, Any]:
    for fname in ("odm_weights.jsonl", "doremi_weights.jsonl", "ado_weights.jsonl"):
        fpath = run_dir / fname
        if fpath.is_file():
            rows = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows:
                continue
            traj = [r["domain_weights"] for r in rows]
            tv_diffs = [
                0.5 * sum(abs(float(a) - float(b)) for a, b in zip(traj[i], traj[i - 1]))
                for i in range(1, len(traj))
            ]
            avg_file = run_dir / "doremi_average_weights.json"
            final_or_avg = (
                json.loads(avg_file.read_text(encoding="utf-8"))["average_weights"]
                if avg_file.is_file()
                else traj[-1]
            )
            return {
                "updates": len(traj),
                "final_weights": traj[-1],
                "effective_weights": final_or_avg,
                "entropy": _entropy(final_or_avg),
                "tv_volatility": sum(tv_diffs) / len(tv_diffs) if tv_diffs else 0.0,
            }
    return {"updates": 0, "final_weights": None, "effective_weights": None, "entropy": None, "tv_volatility": 0.0}


def _load_train_loss(run_dir: Path) -> float | None:
    tr = run_dir / "train_results.json"
    if tr.is_file():
        data = json.loads(tr.read_text(encoding="utf-8"))
        if "train_loss" in data:
            return float(data["train_loss"])
    ts = run_dir / "trainer_state.json"
    if ts.is_file():
        hist = json.loads(ts.read_text(encoding="utf-8")).get("log_history", [])
        losses = [float(x["loss"]) for x in hist if "loss" in x]
        if losses:
            return losses[-1]
    return None


def summarize_speed_track(speed_manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped_ok: dict[str, list[dict[str, Any]]] = {}
    grouped_meta: dict[str, dict[str, Any]] = {}
    order_keys: list[str] = []

    for item in speed_manifest:
        key = f"{item['family']}::{item['variant']}"
        if key not in grouped_ok:
            grouped_ok[key] = []
            grouped_meta[key] = {
                "family": item["family"],
                "variant": item["variant"],
                "stage_label": item.get("stage_label", ""),
                "description": item.get("description", item["variant"]),
                "statuses": [],
                "errors": [],
            }
            order_keys.append(key)

        status = item.get("status", "OK")
        grouped_meta[key]["statuses"].append(status)
        if item.get("error"):
            grouped_meta[key]["errors"].append(item["error"])

        run_dir = Path(item["output_dir"])
        timing_file = run_dir / "steady_state_timing.json"
        if status != "OK" or not timing_file.is_file():
            continue
        timing = json.loads(timing_file.read_text(encoding="utf-8"))
        grouped_ok[key].append(
            {
                **item,
                "timing": timing,
                "train_loss": _load_train_loss(run_dir),
                "policy": _load_policy_trajectory(run_dir),
            }
        )

    family_baselines: dict[str, float] = {}
    family_prev_tok_s: dict[str, float] = {}
    family_base_mem: dict[str, float] = {}
    summaries: list[dict[str, Any]] = []
    for key in order_keys:
        meta = grouped_meta[key]
        runs = grouped_ok[key]
        family = meta["family"]
        variant = meta["variant"]
        stage_label = meta.get("stage_label", "")
        desc = meta["description"]

        if not runs:
            fail_status = next((s for s in meta["statuses"] if s != "OK"), "NO_DATA")
            summaries.append(
                {
                    "family": family,
                    "variant": variant,
                    "stage_label": stage_label,
                    "description": desc,
                    "status": fail_status,
                    "repetitions": 0,
                    "median_tokens_s": None,
                    "median_samples_s": None,
                    "median_wall_step_ms": None,
                    "median_gpu_p50_ms": None,
                    "median_gpu_p95_ms": None,
                    "normal_step_p50_ms": None,
                    "boundary_step_p50_ms": None,
                    "median_steady_peak_mib": None,
                    "median_reserved_mib": None,
                    "delta_steady_mib_vs_base": None,
                    "marginal_gain_pct": None,
                    "speedup_vs_family_base_pct": None,
                }
            )
            continue

        tok_s = [r["timing"]["nominal_tokens_per_second"] for r in runs]
        samp_s = [r["timing"]["samples_per_second"] for r in runs]
        wall_ms = [r["timing"]["mean_step_wall_ms"] for r in runs]
        p50_ms = [r["timing"]["step_latency"].get("gpu_p50_ms") or r["timing"]["mean_step_wall_ms"] for r in runs]
        p95_ms = [r["timing"]["step_latency"].get("gpu_p95_ms") or r["timing"]["mean_step_wall_ms"] for r in runs]
        norm_ms = [
            r["timing"]["step_latency"].get("normal_step_p50_ms")
            for r in runs
            if r["timing"]["step_latency"].get("normal_step_p50_ms") is not None
        ]
        bnd_ms = [
            r["timing"]["step_latency"].get("boundary_step_p50_ms")
            for r in runs
            if r["timing"]["step_latency"].get("boundary_step_p50_ms") is not None
        ]
        steady_mem = [r["timing"]["memory_mib"]["steady_peak_allocated_mib"] for r in runs]
        reserved_mem = [r["timing"]["memory_mib"]["steady_peak_reserved_mib"] for r in runs]
        losses = [r["train_loss"] for r in runs if r["train_loss"] is not None]

        med_tok_s = statistics.median(tok_s)
        med_steady_mem = statistics.median(steady_mem)
        if family not in family_baselines:
            family_baselines[family] = med_tok_s
            family_base_mem[family] = med_steady_mem
            marginal_pct = 0.0
        else:
            prev_t = family_prev_tok_s[family]
            marginal_pct = (med_tok_s / prev_t - 1.0) * 100.0 if prev_t > 0 else 0.0
        family_prev_tok_s[family] = med_tok_s
        gain_pct = (med_tok_s / family_baselines[family] - 1.0) * 100.0 if family_baselines[family] > 0 else 0.0
        delta_mem_mib = med_steady_mem - family_base_mem[family]

        summaries.append(
            {
                "family": family,
                "variant": variant,
                "stage_label": stage_label,
                "description": desc,
                "status": "OK",
                "repetitions": len(runs),
                "median_tokens_s": med_tok_s,
                "min_tokens_s": min(tok_s),
                "max_tokens_s": max(tok_s),
                "median_samples_s": statistics.median(samp_s),
                "median_wall_step_ms": statistics.median(wall_ms),
                "median_gpu_p50_ms": statistics.median(p50_ms),
                "median_gpu_p95_ms": statistics.median(p95_ms),
                "normal_step_p50_ms": statistics.median(norm_ms) if norm_ms else None,
                "boundary_step_p50_ms": statistics.median(bnd_ms) if bnd_ms else None,
                "median_steady_peak_mib": med_steady_mem,
                "median_reserved_mib": statistics.median(reserved_mem),
                "delta_steady_mib_vs_base": delta_mem_mib,
                "median_train_loss": statistics.median(losses) if losses else None,
                "marginal_gain_pct": marginal_pct,
                "speedup_vs_family_base_pct": gain_pct,
                "runs": runs,
            }
        )
    return summaries


def audit_quality_and_gates(quality_manifest: list[dict[str, Any]]) -> dict[str, Any]:
    records: dict[str, dict[str, Any]] = {}
    for item in quality_manifest:
        name = item["name"]
        status = item.get("status", "OK")
        run_dir = Path(item["output_dir"])
        ppl_file = Path(item["ppl_file"])
        ppl_data = (
            json.loads(ppl_file.read_text(encoding="utf-8"))
            if status == "OK" and ppl_file.is_file()
            else None
        )
        policy_dir = Path(item.get("policy_dir", item["output_dir"]))
        records[name] = {
            **item,
            "status": status,
            "train_loss": _load_train_loss(run_dir) if status == "OK" else None,
            "policy": _load_policy_trajectory(policy_dir) if status == "OK" else {"updates": 0, "entropy": None},
            "ppl": ppl_data,
        }

    q1_gates: list[dict[str, Any]] = []
    for name, rec in records.items():
        ctrl_name = rec.get("equivalence_control")
        if not ctrl_name or ctrl_name not in records:
            continue
        ctrl = records[ctrl_name]
        if rec["status"] != "OK" or ctrl["status"] != "OK":
            q1_gates.append(
                {
                    "candidate": name,
                    "control": ctrl_name,
                    "train_loss_abs_diff": None,
                    "weight_linf_diff": None,
                    "weight_cosine": None,
                    "weight_jsd": None,
                    "macro_ppl_rel_delta_pct": None,
                    "verdict": "SKIPPED",
                    "notes": f"candidate={rec['status']}, control={ctrl['status']}",
                }
            )
            continue

        loss_diff = (
            abs(rec["train_loss"] - ctrl["train_loss"])
            if rec["train_loss"] is not None and ctrl["train_loss"] is not None
            else None
        )
        w_opt = rec["policy"].get("effective_weights")
        w_ctrl = ctrl["policy"].get("effective_weights")
        linf = max(abs(a - b) for a, b in zip(w_opt, w_ctrl)) if (w_opt and w_ctrl) else None
        cos = _cosine(w_opt, w_ctrl) if (w_opt and w_ctrl) else None
        jsd = _jsd(w_opt, w_ctrl) if (w_opt and w_ctrl) else None

        ppl_rel_pct = None
        if rec["ppl"] and ctrl["ppl"] and ctrl["ppl"]["macro_ppl"] > 0:
            ppl_rel_pct = (rec["ppl"]["macro_ppl"] - ctrl["ppl"]["macro_ppl"]) / ctrl["ppl"]["macro_ppl"] * 100.0

        passed = True
        reasons = []
        if loss_diff is not None and loss_diff > 1e-2:
            passed = False
            reasons.append(f"|ΔL_train|={loss_diff:.5f} > 0.01")
        if linf is not None and linf > 1e-2:
            passed = False
            reasons.append(f"||Δw||_inf={linf:.5f} > 0.01")
        if ppl_rel_pct is not None and ppl_rel_pct > 0.5:
            passed = False
            reasons.append(f"ΔMacroPPL={ppl_rel_pct:+.3f}% > +0.5%")

        q1_gates.append(
            {
                "candidate": name,
                "control": ctrl_name,
                "train_loss_abs_diff": loss_diff,
                "weight_linf_diff": linf,
                "weight_cosine": cos,
                "weight_jsd": jsd,
                "macro_ppl_rel_delta_pct": ppl_rel_pct,
                "verdict": "PASS" if passed else "FAIL",
                "notes": "; ".join(reasons) if reasons else "Within BF16 equivalence tolerances",
            }
        )

    return {"models": list(records.values()), "q1_equivalence_gates": q1_gates}


def render_markdown(summary: dict[str, Any]) -> str:
    mode_label = {"step": "Module S 单步速度与显存评测", "ppl": "Module Q 整体 PPL 与非退化评测"}.get(
        summary.get("mode", "all"), "端到端全量评测"
    )
    lines = [
        f"# DataFlex {mode_label}报告（Tier: `{summary['tier']}`）",
        "",
        f"- **模型**：`{summary['model']}` | **序列长度**：`{summary['cutoff_len']}` | **世界大小 (GPUs)**：`{summary['world_size']}`",
        f"- **数据域**：`{', '.join(summary['domains'])}`",
        "",
    ]

    if summary["speed_summaries"]:
        lines.extend(
            [
                "## Module S：单步速度、延迟分位数与峰值显存消融结果",
                "",
                "| 家族 | 演进阶段 | 变体 | 状态 | 稳态吞吐 (tok/s) | 单步墙钟 (ms) | GPU P50 / P95 (ms) | 普通步 / 边界步 P50 (ms) | 稳态峰值显存 (MiB) | 显存变化 | 单步边际增益 | 相对上游总加速 |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in summary["speed_summaries"]:
            st_lbl = s.get("stage_label") or "—"
            if s["status"] != "OK":
                lines.append(
                    f"| `{s['family']}` | {st_lbl} | `{s['variant']}` | **{s['status']}** | — | — | — | — | — | — | — | — |"
                )
                continue
            if s["normal_step_p50_ms"] is not None and s["boundary_step_p50_ms"] is not None:
                nb = f"{s['normal_step_p50_ms']:.1f} / {s['boundary_step_p50_ms']:.1f}"
            elif s["normal_step_p50_ms"] is not None:
                nb = f"{s['normal_step_p50_ms']:.1f} / —"
            elif s["boundary_step_p50_ms"] is not None:
                nb = f"— / {s['boundary_step_p50_ms']:.1f}"
            else:
                nb = "—"
            d_mem = s.get("delta_steady_mib_vs_base")
            d_mem_s = f"{d_mem:+.1f}" if d_mem is not None else "—"
            marg_s = f"{s.get('marginal_gain_pct', 0.0):+.2f}%"
            lines.append(
                f"| `{s['family']}` | {st_lbl} | `{s['variant']}` | OK | **{s['median_tokens_s']:,.0f}** | "
                f"{s['median_wall_step_ms']:.2f} | {s['median_gpu_p50_ms']:.2f} / {s['median_gpu_p95_ms']:.2f} | "
                f"{nb} | {s['median_steady_peak_mib']:,.1f} | {d_mem_s} | {marg_s} | **{s['speedup_vs_family_base_pct']:+.2f}%** |"
            )
        lines.append("")

    q_models = summary["quality"]["models"]
    if q_models:
        domains = summary["domains"]
        dom_headers = " | ".join(f"`{d}` PPL" for d in domains)
        dom_sep = " | ".join("---:" for _ in domains)
        lines.extend(
            [
                "## Module Q：多域留出验证集整体困惑度（Held-Out PPL）与策略健康度",
                "",
                f"| 模型路径 | 状态 | 末步训练 Loss | Macro PPL ↓ | Worst-Domain PPL ↓ | {dom_headers} | 策略熵 $H(w)$ | 步间波动 TV ↓ |",
                f"|---|---|---:|---:|---:| {dom_sep} |---:|---:|",
            ]
        )
        for m in q_models:
            if m.get("status", "OK") != "OK":
                empty_d = " | ".join("—" for _ in domains)
                lines.append(f"| `{m['name']}` | **{m['status']}** | — | — | — | {empty_d} | — | — |")
                continue
            ppl = m["ppl"] or {}
            per_d = ppl.get("per_domain", {})
            d_vals = " | ".join(f"{per_d[d]['ppl']:.2f}" if d in per_d else "—" for d in domains)
            t_loss = f"{m['train_loss']:.4f}" if m["train_loss"] is not None else "—"
            mac = f"**{ppl['macro_ppl']:.2f}**" if "macro_ppl" in ppl else "—"
            wst = f"{ppl['worst_domain_ppl']:.2f} (`{ppl['worst_domain']}`)" if "worst_domain_ppl" in ppl else "—"
            ent = f"{m['policy']['entropy']:.4f}" if m["policy"].get("entropy") is not None else "—"
            tv = f"{m['policy']['tv_volatility']:.4f}" if m["policy"].get("updates", 0) > 1 else "—"
            lines.append(f"| `{m['name']}` | OK | {t_loss} | {mac} | {wst} | {d_vals} | {ent} | {tv} |")
        lines.append("")

    gates = summary["quality"]["q1_equivalence_gates"]
    if gates:
        lines.extend(
            [
                "## Track Q1：系统等价优化数值与效果非退化门禁审计",
                "",
                "| 优化变体 | 对照基线 | $|\\Delta L_{\\text{train}}|$ | $\\|\\Delta w\\|_\\infty$ | $\\cos(w)$ | $\\Delta$ Macro PPL | 门禁结论 |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for g in gates:
            ld = f"{g['train_loss_abs_diff']:.6f}" if g["train_loss_abs_diff"] is not None else "—"
            wd = f"{g['weight_linf_diff']:.6f}" if g["weight_linf_diff"] is not None else "—"
            cs = f"{g['weight_cosine']:.6f}" if g["weight_cosine"] is not None else "—"
            pd = f"{g['macro_ppl_rel_delta_pct']:+.3f}%" if g["macro_ppl_rel_delta_pct"] is not None else "—"
            lines.append(
                f"| `{g['candidate']}` | `{g['control']}` | {ld} | {wd} | {cs} | {pd} | **{g['verdict']}** ({g['notes']}) |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def render_html(summary: dict[str, Any]) -> str:
    domains = summary["domains"]
    speed_rows = []
    for s in summary["speed_summaries"]:
        st_lbl = html.escape(s.get("stage_label") or "—")
        if s["status"] != "OK":
            speed_rows.append(
                f"<tr><td><code>{html.escape(s['family'])}</code></td><td>{st_lbl}</td>"
                f"<td><strong>{html.escape(s['variant'])}</strong><br><small>{html.escape(s['description'])}</small></td>"
                f"<td><span class='badge fail'>{html.escape(s['status'])}</span></td>"
                f"<td colspan='8' class='num'>未完成完整测速窗口（支持单独隔离调优）</td></tr>"
            )
            continue
        if s["normal_step_p50_ms"] is not None and s["boundary_step_p50_ms"] is not None:
            nb = f"{s['normal_step_p50_ms']:.1f} / {s['boundary_step_p50_ms']:.1f}"
        elif s["normal_step_p50_ms"] is not None:
            nb = f"{s['normal_step_p50_ms']:.1f} / —"
        elif s["boundary_step_p50_ms"] is not None:
            nb = f"— / {s['boundary_step_p50_ms']:.1f}"
        else:
            nb = "—"
        gain_cls = "pos" if s["speedup_vs_family_base_pct"] >= 0 else "neg"
        marg = s.get("marginal_gain_pct", 0.0)
        marg_cls = "pos" if marg >= 0 else "neg"
        d_mem = s.get("delta_steady_mib_vs_base") or 0.0
        mem_cls = "pos" if d_mem <= 0 else "neg"
        speed_rows.append(
            f"<tr><td><code>{html.escape(s['family'])}</code></td><td>{st_lbl}</td>"
            f"<td><strong>{html.escape(s['variant'])}</strong><br><small>{html.escape(s['description'])}</small></td>"
            f"<td><span class='badge pass'>OK</span></td>"
            f"<td class='num'><strong>{s['median_tokens_s']:,.0f}</strong></td>"
            f"<td class='num'>{s['median_wall_step_ms']:.2f}</td>"
            f"<td class='num'>{s['median_gpu_p50_ms']:.2f} / {s['median_gpu_p95_ms']:.2f}</td>"
            f"<td class='num'>{nb}</td>"
            f"<td class='num'>{s['median_steady_peak_mib']:,.1f}</td>"
            f"<td class='num {mem_cls}'>{d_mem:+.1f}</td>"
            f"<td class='num {marg_cls}'>{marg:+.2f}%</td>"
            f"<td class='num {gain_cls}'><strong>{s['speedup_vs_family_base_pct']:+.2f}%</strong></td></tr>"
        )

    dom_th = "".join(f"<th class='num'>{html.escape(d)} PPL</th>" for d in domains)
    qual_rows = []
    for m in summary["quality"]["models"]:
        if m.get("status", "OK") != "OK":
            qual_rows.append(
                f"<tr><td><strong>{html.escape(m['name'])}</strong></td>"
                f"<td><span class='badge fail'>{html.escape(m['status'])}</span></td>"
                f"<td colspan='{5 + len(domains)}' class='num'>未跑完全程收敛</td></tr>"
            )
            continue
        ppl = m["ppl"] or {}
        per_d = ppl.get("per_domain", {})
        dom_tds = "".join(
            f"<td class='num'>{per_d[d]['ppl']:.2f}</td>" if d in per_d else "<td class='num'>—</td>"
            for d in domains
        )
        t_loss = f"{m['train_loss']:.4f}" if m["train_loss"] is not None else "—"
        mac = f"<strong>{ppl['macro_ppl']:.2f}</strong>" if "macro_ppl" in ppl else "—"
        wst = (
            f"{ppl['worst_domain_ppl']:.2f} (<code>{html.escape(ppl['worst_domain'])}</code>)"
            if "worst_domain_ppl" in ppl
            else "—"
        )
        ent = f"{m['policy']['entropy']:.4f}" if m["policy"].get("entropy") is not None else "—"
        tv = f"{m['policy']['tv_volatility']:.4f}" if m["policy"].get("updates", 0) > 1 else "—"
        qual_rows.append(
            f"<tr><td><strong>{html.escape(m['name'])}</strong><br><small>{html.escape(m.get('description', ''))}</small></td>"
            f"<td><span class='badge pass'>OK</span></td>"
            f"<td class='num'>{t_loss}</td><td class='num'>{mac}</td><td class='num'>{wst}</td>"
            f"{dom_tds}<td class='num'>{ent}</td><td class='num'>{tv}</td></tr>"
        )

    gate_rows = []
    for g in summary["quality"]["q1_equivalence_gates"]:
        badge = "pass" if g["verdict"] == "PASS" else "fail"
        ld = f"{g['train_loss_abs_diff']:.6f}" if g["train_loss_abs_diff"] is not None else "—"
        wd = f"{g['weight_linf_diff']:.6f}" if g["weight_linf_diff"] is not None else "—"
        cs = f"{g['weight_cosine']:.6f}" if g["weight_cosine"] is not None else "—"
        pd = f"{g['macro_ppl_rel_delta_pct']:+.3f}%" if g["macro_ppl_rel_delta_pct"] is not None else "—"
        gate_rows.append(
            f"<tr><td><code>{html.escape(g['candidate'])}</code></td>"
            f"<td><code>{html.escape(g['control'])}</code></td>"
            f"<td class='num'>{ld}</td><td class='num'>{wd}</td><td class='num'>{cs}</td><td class='num'>{pd}</td>"
            f"<td><span class='badge {badge}'>{g['verdict']}</span> <small>{html.escape(g['notes'])}</small></td></tr>"
        )

    speed_section = ""
    if speed_rows:
        speed_section = f"""
  <div class="card">
    <h2>Module S：单步速度、延迟分布与峰值显存消融</h2>
    <table>
      <thead><tr><th>家族</th><th>演进阶段</th><th>变体</th><th>状态</th><th class="num">稳态吞吐 (tok/s)</th><th class="num">单步墙钟 (ms)</th><th class="num">GPU P50 / P95 (ms)</th><th class="num">普通步 / 边界步 P50 (ms)</th><th class="num">稳态峰值显存 (MiB)</th><th class="num">显存变化 (MiB)</th><th class="num">单步边际增益</th><th class="num">相对上游总加速</th></tr></thead>
      <tbody>{''.join(speed_rows)}</tbody>
    </table>
  </div>"""

    qual_section = ""
    if qual_rows:
        qual_section = f"""
  <div class="card">
    <h2>Module Q：留出验证集整体困惑度（Held-Out PPL）与策略健康度</h2>
    <table>
      <thead><tr><th>模型路径</th><th>状态</th><th class="num">末步训练 Loss</th><th class="num">Macro PPL ↓</th><th class="num">Worst-Domain PPL ↓</th>{dom_th}<th class="num">策略熵 H(w)</th><th class="num">步间波动 TV ↓</th></tr></thead>
      <tbody>{''.join(qual_rows)}</tbody>
    </table>
  </div>"""

    gate_section = ""
    if gate_rows:
        gate_section = f"""
  <div class="card">
    <h2>Track Q1：系统等价优化非退化门禁审计</h2>
    <table>
      <thead><tr><th>优化变体</th><th>对照基线</th><th class="num">|ΔL_train|</th><th class="num">||Δw||_inf</th><th class="num">cos(w)</th><th class="num">Δ Macro PPL</th><th>门禁结论</th></tr></thead>
      <tbody>{''.join(gate_rows)}</tbody>
    </table>
  </div>"""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>DataFlex 评测报告 ({html.escape(summary['tier'])} / {html.escape(summary.get('mode', 'all'))})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#f8fafc; color:#0f172a; max-width:1260px; margin:0 auto; padding:32px 24px; line-height:1.6; }}
  .header {{ background:linear-gradient(135deg,#0f172a,#1d4ed8); color:#fff; padding:26px 32px; border-radius:14px; margin-bottom:24px; }}
  .header h1 {{ margin:0 0 6px; font-size:1.55rem; }}
  .header p {{ margin:0; color:#cbd5e1; font-size:0.92rem; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:20px 22px; margin-bottom:22px; box-shadow:0 1px 3px rgba(15,23,42,0.05); overflow-x:auto; }}
  h2 {{ margin:0 0 14px; font-size:1.18rem; border-bottom:2px solid #e2e8f0; padding-bottom:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.86rem; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #e2e8f0; text-align:left; vertical-align:middle; }}
  th {{ background:#f1f5f9; font-weight:700; white-space:nowrap; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pos {{ color:#059669; }} .neg {{ color:#dc2626; }}
  code {{ background:#f1f5f9; padding:2px 6px; border-radius:4px; font-size:0.84em; }}
  small {{ color:#64748b; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700; }}
  .badge.pass {{ background:#ecfdf5; color:#059669; border:1px solid #a7f3d0; }}
  .badge.fail {{ background:#fff1f2; color:#e11d48; border:1px solid #fecdd3; }}
</style>
</head>
<body>
  <div class="header">
    <h1>DataFlex 动态数据混合评测报告（Tier: {html.escape(summary['tier'])} · Mode: {html.escape(summary.get('mode', 'all'))}）</h1>
    <p>模型：{html.escape(summary['model'])} · 序列长度：{summary['cutoff_len']} · GPUs：{summary['world_size']} · 数据域：{html.escape(', '.join(domains))}</p>
  </div>{speed_section}{qual_section}{gate_section}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit speed, VRAM, and non-degradation metrics.")
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, default="eval")
    args = parser.parse_args()

    meta = json.loads(args.run_manifest.read_text(encoding="utf-8"))
    speed_summaries = summarize_speed_track(meta.get("speed_runs", []))
    quality_audit = audit_quality_and_gates(meta.get("quality_runs", []))

    summary = {
        "mode": meta.get("mode", "all"),
        "tier": meta["tier"],
        "model": meta["model"],
        "cutoff_len": meta["cutoff_len"],
        "world_size": meta["world_size"],
        "domains": meta["domains"],
        "speed_summaries": speed_summaries,
        "quality": quality_audit,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / f"{args.prefix}_report.md").write_text(render_markdown(summary), encoding="utf-8")
    (args.output_dir / f"{args.prefix}_report.html").write_text(render_html(summary), encoding="utf-8")
    print(f"[audit_non_degradation] reports written to {args.output_dir}/{args.prefix}_report.{{md,html}}")


if __name__ == "__main__":
    main()
