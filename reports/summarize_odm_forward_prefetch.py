#!/usr/bin/env python3
"""Validate and summarize same-allocation fresh ODM feedback / worker prefetch."""
import argparse
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text())


def describe(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="extracted archive with root-0/checkpoints/odm")
    parser.add_argument("--checkpoint-root", type=Path, help="explicit root containing w1/ and w10/")
    parser.add_argument("--world-size", type=int, default=16)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, summaries = [], {}
    base = args.checkpoint_root or args.root / "root-0/checkpoints/odm"
    for window in (1, 10):
        boundaries = list(range(5, 100, window))
        policy_steps = boundaries[1:]
        groups = {variant: [] for variant in ("late", "early")}
        pairs = []
        for round_id in (1, 2, 3):
            round_policies = {}
            for variant in ("late", "early"):
                directory = base / f"w{window}/r{round_id}-{variant}"
                metrics = load(directory / "all_results.json")
                timing = load(directory / "steady_state_timing.json")
                state = load(directory / "trainer_state.json")
                policy = [json.loads(line) for line in (directory / "odm_weights.jsonl").read_text().splitlines()]
                assert state["global_step"] == 100, directory
                assert timing["world_size"] == args.world_size and timing["global_batch_size"] == args.world_size, directory
                assert timing["start_completed_step"] == 20 and timing["end_completed_step"] == 100, directory
                assert timing["measured_optimizer_steps"] == 80, directory
                assert timing["policy_warmup_steps"] == 5 and timing["policy_update_steps"] == window, directory
                assert timing["reuse_loader"], directory
                assert timing["sampling_plan_builds"] == 1 + len(boundaries), directory
                assert timing["odm_policy_sync_count"] == len(policy_steps), directory
                assert timing["odm_forward_prefetch"] == (variant == "early"), directory
                assert timing["odm_forward_prefetch_count"] == (len(boundaries) if variant == "early" else 0), directory
                assert [row["step"] for row in policy] == policy_steps, directory
                assert all(row["sync_policy"] and row["feedback_sync_mode"] == "global_last_batch_mean"
                           and row["domain_names"] == ["wiki_demo", "c4_demo"] for row in policy), directory
                assert all(math.isfinite(v) for row in policy for key in
                           ("domain_weights", "estimated_rewards", "feedback_loss_means") for v in row[key]), directory
                elapsed = timing["max_rank_elapsed_seconds"]
                assert math.isfinite(elapsed) and elapsed > 0, directory
                assert math.isclose(timing["samples_per_second"], 80 * args.world_size / elapsed, rel_tol=1e-12), directory
                assert all(math.isfinite(metrics[key]) for key in ("train_runtime", "train_loss")), directory
                record = {"window": window, "round": round_id, "variant": variant,
                          "metrics": metrics, "timing": timing, "artifact_dir": str(directory)}
                records.append(record)
                groups[variant].append(record)
                round_policies[variant] = policy
            late, early = groups['late'][-1], groups['early'][-1]
            differences = {}
            for key in ("domain_weights", "estimated_rewards", "feedback_loss_means", "feedback_counts"):
                differences[f"max_abs_{key}_difference"] = max(abs(a-b)
                    for left, right in zip(round_policies['late'], round_policies['early'])
                    for a, b in zip(left[key], right[key]))
            pairs.append({"round": round_id,
                          "steady_throughput_gain_percent": 100 * (early['timing']['samples_per_second'] /
                                                                      late['timing']['samples_per_second'] - 1),
                          "train_loss_abs_difference": abs(early['metrics']['train_loss'] - late['metrics']['train_loss']),
                          **differences})
        group_summary = {}
        for variant, group in groups.items():
            group_summary[variant] = {
                "steady_samples_per_second": describe([r['timing']['samples_per_second'] for r in group]),
                "steady_nominal_tokens_per_second": describe([r['timing']['nominal_tokens_per_second'] for r in group]),
                "steady_seconds": describe([r['timing']['max_rank_elapsed_seconds'] for r in group]),
                "full_train_seconds": describe([r['metrics']['train_runtime'] for r in group]),
            }
        ratio = (group_summary['early']['steady_samples_per_second']['median'] /
                 group_summary['late']['steady_samples_per_second']['median'])
        summaries[str(window)] = {"groups": group_summary, "pairs": pairs,
                                  "median_throughput_gain_percent": 100*(ratio-1)}
    result = {"schema_version": 1, "job_id": args.job_id, "protocol": {
        "optimizer_steps": 100, "timing_excluded_steps": 20, "global_batch": args.world_size,
        "world_size": args.world_size,
        "per_gpu_batch": 1, "gradient_accumulation": 1, "sequence_length": 2048,
        "domains": ["wiki_demo", "c4_demo"], "update_windows": [1, 10],
        "repetitions": 3, "order": "AB/BA/AB; windows rotated between rounds",
        "preserved": ["last-batch first-domain feedback", "global feedback mean", "policy effective window",
                      "finite plan counts and rounding", "boundary barriers and cache clearing", "worker reuse"],
    }, "windows": summaries, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    for window, summary in summaries.items():
        print(f"U={window}: median steady throughput gain {summary['median_throughput_gain_percent']:+.2f}%; "
              f"paired gains {[round(p['steady_throughput_gain_percent'],2) for p in summary['pairs']]}")


if __name__ == '__main__':
    main()
