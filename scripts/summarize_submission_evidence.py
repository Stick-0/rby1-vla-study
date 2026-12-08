#!/usr/bin/env python3
"""Recalculate assignment evidence from published JSON; never run evaluations.

Only the Python standard library is required. --check verifies that the saved
artifact equals a fresh deterministic calculation, including source hashes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/results/submission_evidence.json"
TASKS = tuple(f"T{i}" for i in range(1, 11))
REQUIRED_SEEDS = tuple(range(100000, 100050))
EXPERIMENTS = (
    ("baseline", 25000, None),
    ("strategy_replacement", 25000, "strategy_replacement_manifest.json"),
    ("drawer_clearance_budget25k", 25000, "drawer_budget25k_manifest.json"),
    ("drawer_clearance_balanced", 100000, "drawer_clearance_balanced_manifest.json"),
    ("expanded1000_balanced150k", 150000, "expanded1000_manifest.json"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Evidence:
    def __init__(self):
        self.sources = {}

    def source(self, relative):
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT), f"Source outside repository: {relative}")
        data = path.read_bytes()
        self.sources[relative] = {"path": relative, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        return data

    def read(self, relative):
        return json.loads(self.source(relative))


def aggregate(rows):
    counts = []
    for task in TASKS:
        selected = [success for (name, _), success in rows.items() if name == task]
        require(selected, f"Missing task: {task}")
        counts.append({"task": task, "episodes": len(selected), "successes": sum(selected),
                       "failures": len(selected) - sum(selected), "success_rate": sum(selected) / len(selected)})
    rates = [row["success_rate"] for row in counts]
    successes = sum(rows.values())
    return {
        "episodes": len(rows), "successes": successes, "failures": len(rows) - successes,
        "micro_success_rate": successes / len(rows),
        "macro_mean_success_rate": statistics.mean(rates),
        "macro_mean_percent": statistics.mean(rates) * 100,
        "task_population_sd": statistics.pstdev(rates),
        "task_population_sd_percentage_points": statistics.pstdev(rates) * 100,
        "dispersion_definition": {
            "unit": "success rate across the ten task means", "task_count": len(TASKS), "ddof": 0,
            "formula": "sqrt(sum((task_success_rate - macro_mean)^2) / 10)",
            "interpretation": "between-task dispersion, not repeated-training-seed SD or uncertainty of the mean",
            "repeated_training_seed_sd": None,
        },
        "tasks": counts,
    }


def coverage(rows):
    tasks = []
    for task in TASKS:
        actual = sorted(seed for name, seed in rows if name == task)
        missing = sorted(set(REQUIRED_SEEDS) - set(actual))
        extra = sorted(set(actual) - set(REQUIRED_SEEDS))
        tasks.append({"task": task, "required_episodes": 50, "actual_episodes": len(actual),
                      "actual_seeds": actual, "missing_seeds": missing, "unexpected_seeds": extra,
                      "complete": not missing and not extra})
    return {"required_episodes": 500, "actual_episodes": len(rows),
            "complete": all(row["complete"] for row in tasks),
            "missing_episodes": sum(len(row["missing_seeds"]) for row in tasks), "tasks": tasks}


def load_outcomes(evidence, name):
    prefix = f"artifacts/results/{name}" + ("" if name == "baseline" else "/eval")
    rows, summaries = {}, {}
    for task in TASKS:
        episodes = evidence.read(f"{prefix}/{task}/episodes.json")
        summary = evidence.read(f"{prefix}/{task}/summary.json")
        require(summary["task"] == task, f"Wrong task in {name}/{task}")
        for episode in episodes:
            key = (episode["task"], episode["seed"])
            require(key[0] == task and key not in rows, f"Wrong task or duplicate episode: {name}/{key}")
            require(type(episode["success"]) is bool, f"Non-boolean success: {name}/{key}")
            require(type(key[1]) is int and key[1] in REQUIRED_SEEDS, f"Unexpected seed: {name}/{key}")
            rows[key] = episode["success"]
        require(summary["episodes"] == len(episodes), f"Episode count mismatch: {name}/{task}")
        require(summary["successes"] == sum(row["success"] for row in episodes), f"Success count mismatch: {name}/{task}")
        summaries[task] = summary
    return rows, summaries


def training(evidence, name, steps, manifest_filename):
    if name == "baseline":
        config_path = "artifacts/configs/baseline/train_config.json"
        identity = evidence.read("artifacts/provenance/baseline_training/run.json")
        episodes, frames = identity["dataset_episodes"], identity["dataset_frames"]
        model_sha, sampler = None, None
    else:
        prefix = f"artifacts/results/{name}/train/checkpoints/{steps:06d}/pretrained_model"
        config_path = f"{prefix}/train_config.json"
        identity = evidence.read(f"{prefix}/{manifest_filename}")
        require(identity["training_mode"] == "official" and identity["completed_steps"] == steps,
                f"Incomplete training checkpoint: {name}")
        episodes, frames = identity["dataset_episodes"], identity["dataset_frames"]
        model_sha, sampler = identity["model_sha256"], identity.get("sampler_state")
    config = evidence.read(config_path)
    require(config["steps"] == steps, f"Training step mismatch: {name}")
    policy = config["policy"]
    require(policy["chunk_size"] == policy["n_action_steps"] == 50, f"Unexpected action chunk: {name}")
    require(policy["use_delta_joint_actions_aloha"] is False, f"Unexpected delta action representation: {name}")
    result = {
        "updates": steps, "batch_size": config["batch_size"], "training_seed": config["seed"],
        "recorded_training_seed_count": 1, "dataset_episodes": episodes, "dataset_frames": frames,
        "optimizer": config["optimizer"], "scheduler": config["scheduler"],
        "chunk_size": policy["chunk_size"], "n_action_steps": policy["n_action_steps"],
        "action_representation": "absolute_joint_targets_v1",
        "initial_policy": identity.get("initial_policy", identity.get("base_policy")),
        "recorded_model_sha256": model_sha,
        "sampled_anchor_exposures": steps * config["batch_size"],
        "exposure_note": "update count times batch size; repeated sampled anchors, not unique demonstrations or exact epochs",
        "task_balanced_sampling_record": sampler,
        "configuration_source": config_path,
    }
    if sampler:
        require(sampler["consumed_samples"] == result["sampled_anchor_exposures"], f"Sampler count mismatch: {name}")
    return result


def paired(left, right):
    require(left.keys() == right.keys(), "Paired comparison task/seed mismatch")
    gains = sum(not left[k] and right[k] for k in left)
    losses = sum(left[k] and not right[k] for k in left)
    n = gains + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n) if n else 1.0
    return {"episodes": len(left), "left_successes": sum(left.values()), "right_successes": sum(right.values()),
            "left_rate": sum(left.values()) / len(left), "right_rate": sum(right.values()) / len(right),
            "difference_percentage_points": 100 * (sum(right.values()) - sum(left.values())) / len(left),
            "failure_to_success": gains, "success_to_failure": losses,
            "both_success": sum(left[k] and right[k] for k in left),
            "both_failure": sum(not left[k] and not right[k] for k in left),
            "mcnemar_exact_two_sided_p": p}


def comparison(left_id, right_id, all_rows, episodes_per_task=25):
    keys = all_rows[left_id].keys() & all_rows[right_id].keys()
    seeds = list(range(100000, 100000 + episodes_per_task))
    expected = {(task, seed) for task in TASKS for seed in seeds}
    require(keys == expected, f"Expected {episodes_per_task} shared seeds per task: {left_id}/{right_id}")
    left, right = {k: all_rows[left_id][k] for k in sorted(keys)}, {k: all_rows[right_id][k] for k in sorted(keys)}
    task_pairs = [{"task": task, **paired({k: v for k, v in left.items() if k[0] == task},
                                          {k: v for k, v in right.items() if k[0] == task})} for task in TASKS]
    return {"left": left_id, "right": right_id, "common_seeds_per_task": seeds,
            "combined": paired(left, right), "tasks": task_pairs,
            "left_common_subset": aggregate(left), "right_common_subset": aggregate(right),
            "inference_limit": "fixed trained models on reused evaluation layouts; unadjusted paired test, not repeated-training-seed uncertainty or an independent holdout"}


def failure_stages(evidence, name, rows):
    """Reuse published proxy labels; do not relabel physics or infer causes."""
    by_task, source_rows = {}, []
    if name == "baseline":
        source = "artifacts/results/failure_analysis/analysis.json"
        analysis = evidence.read(source)
        represented = {(row["task"], row["seed"]): row["success"] for row in analysis["episodes"]}
        require(len(represented) == len(analysis["episodes"]) and represented == rows,
                "Baseline failure analysis outcomes differ from published episodes")
        source_rows = [{"task": row["task"], "seed": row["seed"], "stage": row["proxy_stage"]}
                       for row in analysis["episodes"] if not row["success"]]
        saved_total = analysis["failure_stages"]
        saved_tasks = {row["task"]: row["stages"] for row in analysis["tasks"]}
        selector = "episodes[success=false].proxy_stage"
    else:
        source = f"artifacts/results/{name}/analysis/comparison.json"
        analysis = evidence.read(source)
        side = ("expanded150k50" if name == "expanded1000_balanced150k" else
                "control25k" if name == "drawer_clearance_budget25k" else "candidate")
        for task in TASKS:
            source_rows.extend(analysis["tasks"][task]["failure_details"][side])
        saved_total = (analysis["failure_stages"]["baseline_paired500"][side]
                       if name == "expanded1000_balanced150k" else analysis["failure_stages"][side])
        saved_tasks = {task: analysis["tasks"][task]["failure_stages"][side] for task in TASKS}
        selector = f"tasks[Tn].failure_details.{side}"
    failed_keys = {key for key, success in rows.items() if not success}
    keys = [(row["task"], row["seed"]) for row in source_rows]
    require(len(keys) == len(set(keys)) and set(keys) == failed_keys, f"Failure-label coverage mismatch: {name}")
    total = dict(sorted(Counter(row["stage"] for row in source_rows).items()))
    require(total == saved_total, f"Failure-stage total mismatch: {name}")
    for task in TASKS:
        by_task[task] = dict(sorted(Counter(row["stage"] for row in source_rows if row["task"] == task).items()))
        require(by_task[task] == saved_tasks[task], f"Failure-stage task mismatch: {name}/{task}")
    return {"source": source, "selector": selector, "evaluation_episodes": len(rows),
            "labelled_failures": len(source_rows), "counts": total, "tasks": by_task,
            "interpretation": "published heuristic/proxy stage labels; not confirmed physical causes; classifier versions may differ across historical experiments",
            "denominator_warning": "Baseline and expanded150k each have 500 trials; historical intermediate runs have 250. Match task/seed exposure before comparing counts."}


def build():
    evidence = Evidence()
    evidence.source("scripts/summarize_submission_evidence.py")
    experiments, all_rows = {}, {}
    for name, steps, manifest in EXPERIMENTS:
        rows, summaries = load_outcomes(evidence, name)
        all_rows[name] = rows
        model = training(evidence, name, steps, manifest)
        if name == "baseline":
            completion = evidence.read("artifacts/results/baseline/results.json")
            completed_tasks = {row["task"]: row for row in completion["tasks"]}
            require(set(completed_tasks) == set(TASKS), "Baseline aggregate task coverage mismatch")
            for task in TASKS:
                require(completed_tasks[task]["episodes"] == summaries[task]["episodes"] and
                        completed_tasks[task]["successes"] == summaries[task]["successes"],
                        f"Baseline aggregate mismatch: {task}")
        else:
            completion = evidence.read(f"artifacts/results/{name}/status.json")
            require(completion["status"] == "complete" and completion["evaluation"]["evaluated"] == len(rows)
                    and completion["evaluation"]["successes"] == sum(rows.values()),
                    f"Evaluation completion receipt mismatch: {name}")
        experiments[name] = {
            "evaluation_status_as_run": "complete", "statistics": aggregate(rows),
            "assignment_seed_coverage": coverage(rows), "training": model,
            "evaluation_horizon_steps_by_task": {task: summaries[task]["horizon_steps"] for task in TASKS},
            "failure_stages": failure_stages(evidence, name, rows),
        }
    final = "expanded1000_balanced150k"
    parent = "drawer_clearance_balanced"
    require(experiments[final]["assignment_seed_coverage"]["complete"], "Latest model lacks all50 prescribed seeds/task")
    pairs = {
        "baseline_to_100k_common25": comparison("baseline", parent, all_rows),
        "same_data_25k_to_100k": comparison("drawer_clearance_budget25k", parent, all_rows),
        "strategy_v3_to_100k": comparison("strategy_replacement", parent, all_rows),
        "parent100k_to_expanded150k_common25": comparison(parent, final, all_rows),
        "baseline_to_expanded150k_full50": comparison("baseline", final, all_rows, episodes_per_task=50),
    }
    prefix_path = "artifacts/results/drawer_clearance_budget25k/sampling_prefix_check.json"
    prefix = evidence.read(prefix_path)
    require(prefix["status"] == "PASS" and prefix["compared_samples"] == 400000, "Missing same-data prefix evidence")
    require(prefix["first400k_chain_sha256"] == prefix["reference_first400k_chain_sha256"], "Sample prefix chain mismatch")
    return {
        "schema": "assignment-submission-evidence-v2", "evidence_purpose": "assignment reporting",
        "generation": {"method": "CPU standard-library recalculation from existing published evidence",
                       "extra_evaluations_performed": False, "simulator_executed": False,
                       "weights_or_dataset_samples_loaded": False, "deterministic": True},
        "assignment_evaluation_requirement": {"tasks": list(TASKS), "episodes_per_task": 50,
                                              "seeds": list(REQUIRED_SEEDS), "total_episodes": 500},
        "reported_final_model": {"experiment": final, "training_updates": 150000,
                                 "reason": "latest completed model with full50/task public validation; observed common25 improvement over parent is small and not statistically conclusive",
                                 "evaluation_requirement_complete": experiments[final]["assignment_seed_coverage"]["complete"],
                                 "actual_evaluation_episodes": len(all_rows[final]), "required_evaluation_episodes": 500,
                                 "missing_episodes_not_inferred_or_filled": True},
        "experiments": experiments, "paired_comparisons": pairs,
        "same_data_budget_context": {
            "prefix_evidence": prefix_path, "recorded_matching_anchor_prefix": prefix["compared_samples"],
            "matching_prefix_chain_sha256": prefix["first400k_chain_sha256"],
            "sample_exposure_ratio_100k_to_25k": 4,
            "training_steps_and_cosine_decay_changed_together": True,
            "cannot_isolate": ["update-count effect from learning-rate-schedule effect", "variance across training seeds"],
            "training_loss_is_validation_loss": False,
        },
        "reporting_limits": [
            "The latest submission candidate completed150000 optimizer updates on1000 demonstrations, initialized from the public base.",
            "Baseline all-50 results and the paired first-25 baseline subset have different denominators.",
            "Task population SD (ddof=0) describes task heterogeneity, not repeated-seed reproducibility.",
            "Latest150k model completed all50 public seeds/task; the parent100k model has only25/task and is compared only on their common250 pairs.",
            "Demonstration count500->1000, normalization and optimizer/LR budget100k->150k change together; these effects cannot be separated.",
            "Repeatedly inspected evaluation seeds are not an untouched test set; exploratory paired p-values have no multiplicity correction.",
            "Source hashes verify published records; this script does not rerun simulator predicates or validate excluded tensors.",
        ],
        "sources": [evidence.sources[key] for key in sorted(evidence.sources)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recalculate and require exact equality with the saved JSON")
    args = parser.parse_args()
    result = build()
    if args.check:
        require(json.loads(OUTPUT.read_text()) == result, "submission_evidence.json differs from current source evidence; regenerate it")
    else:
        OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "PASS", "mode": "check" if args.check else "write",
                      "output": str(OUTPUT.relative_to(ROOT)), "sources": len(result["sources"]),
                      "final_successes": result["experiments"][result["reported_final_model"]["experiment"]]["statistics"]["successes"],
                      "final_trials": result["reported_final_model"]["actual_evaluation_episodes"],
                      "required_trials": result["reported_final_model"]["required_evaluation_episodes"]}, indent=2))


if __name__ == "__main__":
    main()
