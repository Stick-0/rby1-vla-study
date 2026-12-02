#!/usr/bin/env python3
"""Select verified expert recovery episodes for additional baseline-policy training.

This creates manifests only. It never changes datasets, models, or running jobs.
The existing merged videos are referenced through dataset.episodes, not copied.
"""
import argparse
from collections import Counter
import copy
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from train_failure_recovery_policy import (
    BASELINE, DATASET, POSTPROCESS, REPO_ID, VLA,
    dataset_identity, read, require, sha, validate_dataset, write,
)

RUN = VLA / "runs/finetune_recovery_only_20261130"
EXPECTED_FRAMES = 98173
TASKS = [f"T{i}" for i in range(1, 11)]


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def select_recovery(provenance):
    rows = provenance["episodes"]
    require(len(rows) == 500, "Expected 500 merged provenance episodes")
    indices = [row["episode_index"] for row in rows]
    require(all(type(index) is int for index in indices) and
            sorted(indices) == list(range(500)), "Episode indices must uniquely cover 0..499")
    require(all(row["task"] in TASKS and row["mix_origin"] in
                {"baseline", "induced_recovery"} for row in rows), "Unknown task or origin")
    require(all(type(row["frames"]) is int and row["frames"] > 0 for row in rows),
            "Invalid provenance frame count")
    require(all(row["failed_policy_actions_in_training"] == 0 for row in rows),
            "Failed policy action present in training data")
    counts = Counter((row["task"], row["mix_origin"]) for row in rows)
    require(all(counts[(task, origin)] == 25 for task in TASKS
                for origin in ("baseline", "induced_recovery")), "Expected 25+25 episodes per task")
    selected = sorted((row for row in rows if row["mix_origin"] == "induced_recovery"),
                      key=lambda row: row["episode_index"])
    require(len(selected) == 250 and sum(row["frames"] for row in selected) == EXPECTED_FRAMES,
            "Recovery selection must contain exactly 250 episodes / 98173 frames")
    return selected


def verify_episode_metadata(dataset, rows):
    """Confirm provenance indices and lengths against actual Parquet metadata/data."""
    import pyarrow.parquet as pq

    metadata = []
    for path in sorted((dataset / "meta/episodes").rglob("*.parquet")):
        metadata.extend(pq.read_table(path, columns=["episode_index", "length"]).to_pylist())
    require(len(metadata) == 500 and len({row["episode_index"] for row in metadata}) == 500,
            "Parquet episode metadata must uniquely contain 500 episodes")
    lengths = {row["episode_index"]: row["length"] for row in metadata}
    counts, task_indices = Counter(), {}
    for path in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "task_index"])
        for row in table.to_pylist():
            index, task = row["episode_index"], row["task_index"]
            counts[index] += 1
            task_indices.setdefault(index, set()).add(task)
    require(set(counts) == set(range(500)), "Parquet data episode inventory differs")
    for row in rows:
        index = row["episode_index"]
        require(lengths.get(index) == counts[index] == row["frames"],
                f"Episode {index} provenance/metadata/data length mismatch")
        require(task_indices[index] == {int(row["task"][1:]) - 1},
                f"Episode {index} task mapping mismatch")


def baseline_identity(policy_path=BASELINE):
    policy_path = Path(policy_path).resolve()
    require(policy_path == BASELINE.resolve(), "Must initialize from original baseline 025000")
    step_path = policy_path.parent / "training_state/training_step.json"
    require(read(step_path)["step"] == 25000, "Original checkpoint is not step 25000")
    config = read(policy_path / "train_config.json")
    expected_dataset = VLA / "datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
    require(Path(config["dataset"]["root"]).resolve() == expected_dataset.resolve(),
            "Original checkpoint did not train on the original oracle dataset")
    require(config["policy"]["chunk_size"] == config["policy"]["n_action_steps"] == 50,
            "Baseline action chunk differs from 50")
    files = sorted(path for path in policy_path.iterdir() if path.is_file())
    required = {"model.safetensors", "config.json", "train_config.json", "policy_preprocessor.json",
                "policy_postprocessor.json", "policy_preprocessor_step_5_normalizer_processor.safetensors",
                "policy_postprocessor_step_0_unnormalizer_processor.safetensors"}
    require(required <= {path.name for path in files}, "Baseline checkpoint assets incomplete")
    return {"policy_path": str(policy_path), "step": 25000,
            "initialization": "original_trained_policy_weights_and_processors",
            "training_state_resumed": False,
            "training_step_receipt": {"path": str(step_path), "sha256": sha(step_path)},
            "files_sha256": {path.name: sha(path) for path in files}}


def build_selection(dataset=DATASET, postprocess_run=POSTPROCESS, policy_path=BASELINE, *, full_hash=True):
    dataset, postprocess_run = Path(dataset).resolve(), Path(postprocess_run).resolve()
    args = SimpleNamespace(dataset=dataset, postprocess_run=postprocess_run)
    info = validate_dataset(args)
    identity = dataset_identity(args, full_hash=full_hash)
    provenance_path = dataset / "meta/failure_recovery_provenance.json"
    provenance = read(provenance_path)
    selected = select_recovery(provenance)
    verify_episode_metadata(dataset, provenance["episodes"])
    raw = read(postprocess_run / "raw_validation.json")
    raw_by_id = {row["raw_episode_id"]: row for row in raw["inventory"].values()}
    require(len(raw_by_id) == 500, "Raw validation episode IDs are not unique")
    for row in provenance["episodes"]:
        source = raw_by_id.get(row["raw_episode_id"])
        require(source is not None and all(source[key] == row[key] for key in
                ("task", "mix_origin", "frames", "trajectory_sha256", "failed_policy_actions_in_training")),
                "Merged provenance differs from validated collection inventory")
    receipts = [postprocess_run / name for name in
                ("raw_validation.json", "merged_validation.json", "output_manifest.json")]
    receipts += [Path(raw["source_final_validation"]["path"]), provenance_path]
    indices = [row["episode_index"] for row in selected]
    return {"schema": "recovery-only-finetune-selection-v1", "status": "PASS", "created_at": now(),
            "dataset": {"root": str(dataset), "repo_id": REPO_ID, "episodes": indices},
            "dataset_root": str(dataset),
            "episode_indices": indices, "selected_episodes": 250, "selected_frames": EXPECTED_FRAMES,
            "excluded_baseline_episodes": 250, "source_total_frames": info["total_frames"],
            "tasks": {task: {"episodes": 25, "frames": sum(row["frames"] for row in selected if row["task"] == task),
                             "episode_indices": [row["episode_index"] for row in selected if row["task"] == task]}
                      for task in TASKS},
            "selected_provenance": [{key: row[key] for key in
                                     ("episode_index", "task", "raw_episode_id", "mix_origin", "frames",
                                      "trajectory_sha256", "training_seed", "case_id")}
                                    for row in selected],
            "failed_policy_actions_selected": 0, "data_copied_or_reencoded": False,
            "postprocess_run": str(postprocess_run), "dataset_identity": identity,
            "receipts": {str(path): sha(path) for path in receipts},
            "baseline": baseline_identity(policy_path),
            "normalization_requirement": "Preserve original checkpoint processors during additional training",
            "preparer_source": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__))}}


def comparable(selection):
    result = copy.deepcopy(selection)
    result.pop("created_at", None)
    # Keep file size/timestamps so the lightweight runtime guard detects mutations.
    result["dataset_identity"].pop("full_hash_verified", None)
    return result


def verify_selection(selection_path, *, full_hash=True):
    selection_path = Path(selection_path)
    saved = read(selection_path)
    current = build_selection(saved["dataset"]["root"], saved["postprocess_run"],
                              saved["baseline"]["policy_path"], full_hash=full_hash)
    require(comparable(saved) == comparable(current), "Prepared selection or its inputs changed")
    return {"status": "PASS", "verified_at": now(), "selection_path": str(selection_path.resolve()),
            "selection_sha256": sha(selection_path), "selected_episodes": 250,
            "selected_frames": EXPECTED_FRAMES, "full_dataset_hashes_verified": full_hash,
            "baseline_model_sha256": current["baseline"]["files_sha256"]["model.safetensors"]}


def self_test():
    original = read(DATASET / "meta/failure_recovery_provenance.json")
    selected = select_recovery(original)
    require(len(selected) == 250, "Valid recovery selection failed")
    checks = ["valid_balanced_250_episode_selection"]
    mutations = {
        "reject_duplicate_index": lambda rows: rows[0].update(episode_index=rows[1]["episode_index"]),
        "reject_unknown_origin": lambda rows: rows[0].update(mix_origin="failure_prefix"),
        "reject_failed_actions": lambda rows: rows[0].update(failed_policy_actions_in_training=1),
        "reject_wrong_task": lambda rows: rows[0].update(task="T11"),
        "reject_frame_mismatch": lambda rows: next(row for row in rows if row["mix_origin"] == "induced_recovery").update(frames=1),
        "reject_unbalanced_mix": lambda rows: next(row for row in rows if row["mix_origin"] == "induced_recovery").update(mix_origin="baseline"),
        "reject_missing_episode": lambda rows: rows.pop(),
    }
    for label, mutate in mutations.items():
        bad = copy.deepcopy(original)
        mutate(bad["episodes"])
        try:
            select_recovery(bad)
        except RuntimeError:
            checks.append(label)
        else:
            raise RuntimeError(f"Negative check unexpectedly passed: {label}")
    return {"status": "PASS", "checked_at": now(), "checks": checks,
            "script_sha256": sha(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    selection_path = args.run_dir / "selection.json"
    if args.self_test:
        result = self_test()
        write(args.run_dir / "preparation_cpu_checks.json", result)
    elif args.prepare:
        if selection_path.exists():
            result = verify_selection(selection_path)
        else:
            selection = build_selection()
            write(selection_path, selection)
            result = {"status": "PASS", "prepared_at": now(), "selection_path": str(selection_path),
                      "selection_sha256": sha(selection_path), "selected_episodes": 250,
                      "selected_frames": EXPECTED_FRAMES, "full_dataset_hashes_verified": True,
                      "baseline_model_sha256": selection["baseline"]["files_sha256"]["model.safetensors"]}
        write(args.run_dir / "preparation_validation.json", result)
    else:
        result = verify_selection(selection_path)
        write(args.run_dir / "preparation_validation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
