#!/usr/bin/env python3
"""Validate and summarize the 27-run independent DoReMi plan-lifetime sweep."""

import argparse
import itertools
import json
import math
from pathlib import Path
import statistics


VARIANTS = ("no-reuse", "loader-only", "loader-and-proxy")
WINDOWS = ("10", "50", "full")


def load(path):
    return json.loads(path.read_text())


def describe(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}


def percentage(before, after):
    return 100.0 * (after / before - 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="extracted artifact directory containing root-0/checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.root / "root-0/checkpoints/doremi/step2"
    records = []
    summaries = {}
    for window in WINDOWS:
        by_variant = {variant: [] for variant in VARIANTS}
        policies = []
        losses = []
        average_weights = []
        for round_id in range(1, 4):
            for variant in VARIANTS:
                directory = base / f"w{window}/r{round_id}-{variant}"
                metrics = load(directory / "all_results.json")
                timing = load(directory / "steady_state_timing.json")
                state = load(directory / "trainer_state.json")
                policy = [json.loads(line) for line in (directory / "doremi_weights.jsonl").read_text().splitlines()]
                average = load(directory / "doremi_average_weights.json")
                assert average["update_times"] == 100, directory
                assert average["domain_names"] == ["wiki_demo", "c4_demo"], directory
                assert all(math.isfinite(metrics[key]) for key in ("train_runtime", "train_loss")), directory
                assert all(math.isfinite(value) for row in policy
                           for key in ("domain_weights", "perdomain_scores") for value in row[key]), directory
                assert state["global_step"] == 100, directory
                assert timing["world_size"] == 16 and timing["global_batch_size"] == 16, directory
                assert timing["start_completed_step"] == 20 and timing["end_completed_step"] == 100, directory
                assert timing["measured_optimizer_steps"] == 80, directory
                assert timing["policy_warmup_steps"] == 0 and timing["policy_update_steps"] == 1, directory
                assert str(timing["sampling_plan_steps"]) == window, directory
                assert timing["sampling_plan_builds"] == {"10": 10, "50": 2, "full": 1}[window], directory
                assert timing["weight_updates"] == 100, directory
                assert [row["step"] for row in policy] == list(range(100)), directory
                assert all(row["scoring_timing"] == "same_step" for row in policy), directory
                expected_reuse = 100 if variant == "loader-and-proxy" else 0
                assert timing["proxy_loss_reuse_count"] == expected_reuse, directory
                assert timing["reuse_loader"] == (variant != "no-reuse"), directory
                assert timing["reuse_proxy_loss"] == (variant == "loader-and-proxy"), directory
                assert policy[-1]["proxy_loss_reuse_count"] == expected_reuse, directory
                elapsed = timing["max_rank_elapsed_seconds"]
                assert math.isfinite(elapsed) and elapsed > 0, directory
                assert math.isclose(timing["samples_per_second"], 1280.0 / elapsed, rel_tol=1e-12), directory
                assert math.isclose(timing["nominal_tokens_per_second"], 1280.0 * 2048 / elapsed, rel_tol=1e-12), directory
                record = {
                    "window": window, "round": round_id, "variant": variant,
                    "metrics": metrics, "timing": timing,
                    "full_interval_samples_per_second": 1600.0 / metrics["train_runtime"],
                    "average_weights": average["average_weights"],
                    "artifact_dir": str(directory),
                }
                records.append(record)
                by_variant[variant].append(record)
                policies.append(policy)
                losses.append(metrics["train_loss"])
                average_weights.append(average["average_weights"])
        groups = {}
        for variant, group in by_variant.items():
            groups[variant] = {
                "steady_samples_per_second": describe([r["timing"]["samples_per_second"] for r in group]),
                "steady_nominal_tokens_per_second": describe([r["timing"]["nominal_tokens_per_second"] for r in group]),
                "steady_runtime_seconds": describe([r["timing"]["max_rank_elapsed_seconds"] for r in group]),
                "full_runtime_seconds": describe([r["metrics"]["train_runtime"] for r in group]),
                "full_interval_samples_per_second": describe([r["full_interval_samples_per_second"] for r in group]),
            }
        a, b, c = [groups[variant]["steady_samples_per_second"]["median"] for variant in VARIANTS]
        fa, fb, fc = [groups[variant]["full_interval_samples_per_second"]["median"] for variant in VARIANTS]
        paired = {"loader": [], "proxy_conditional": [], "total": []}
        for index in range(3):
            ra, rb, rc = [by_variant[variant][index]["timing"]["samples_per_second"] for variant in VARIANTS]
            paired["loader"].append(percentage(ra, rb))
            paired["proxy_conditional"].append(percentage(rb, rc))
            paired["total"].append(percentage(ra, rc))
        maxima = {"domain_weights": 0.0, "perdomain_scores": 0.0}
        for left, right in itertools.combinations(policies, 2):
            for key in maxima:
                maxima[key] = max(maxima[key], max(abs(x-y)
                    for row_l, row_r in zip(left, right)
                    for x, y in zip(row_l[key], row_r[key])))
        summaries[window] = {
            "groups": groups,
            "steady_gains_from_variant_medians_percent": {
                "loader": percentage(a, b), "proxy_conditional": percentage(b, c), "total": percentage(a, c),
            },
            "full_interval_gains_from_variant_medians_percent": {
                "loader": percentage(fa, fb), "proxy_conditional": percentage(fb, fc), "total": percentage(fa, fc),
            },
            "within_round_steady_gains_percent": {name: describe(values) for name, values in paired.items()},
            "numerical_checks_within_lifetime": {
                "max_train_loss_abs_difference": max(losses) - min(losses),
                "max_policy_weight_abs_difference": maxima["domain_weights"],
                "max_score_abs_difference": maxima["perdomain_scores"],
                "max_average_weight_abs_difference": max(abs(x-y)
                    for left, right in itertools.combinations(average_weights, 2)
                    for x, y in zip(left, right)),
            },
        }
    output = {
        "schema_version": 1,
        "job_id": "dlc1kubrpnx8jzvu",
        "protocol": {
            "optimizer_steps": 100, "excluded_startup_steps": 20,
            "alpha_update_interval": 1, "policy_warmup_steps": 0,
            "plan_lifetimes": list(WINDOWS), "variants": list(VARIANTS),
            "repetitions_per_variant_and_lifetime": 3,
            "note": "10/50 are chosen systems sensitivity points; complete-run loader follows fixed-uniform Stage-2 lifecycle. Finite quota plans are not iid paper domain draws.",
        },
        "summaries": summaries,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for window, summary in summaries.items():
        rates = [summary["groups"][variant]["steady_samples_per_second"]["median"] for variant in VARIANTS]
        print(window, "samples/s:", ", ".join(f"{v:.3f}" for v in rates),
              "gains:", summary["steady_gains_from_variant_medians_percent"])


if __name__ == "__main__":
    main()
