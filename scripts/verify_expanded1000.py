#!/usr/bin/env python3
"""Audit published expanded1000/150k evidence with the standard library only.

Recorded hashes and receipts are checked without loading excluded weights,
dataset samples or trajectories and without rerunning physics predicates.
"""
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from verify_archive import (ROOT, RESULTS, read, sha256, outcomes, totals,
                            check_paired, config_differences)

NAME = "expanded1000_balanced150k"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = list(range(100000, 100050))
DATASET_REL = "datasets/merged/RBY1-T1-T10-Expanded1000"


def aggregate_check(rows, saved, count):
    assert len(rows) == count * 10
    task_counts = {task: sum(v for (t, _), v in rows.items() if t == task) for task in TASKS}
    rates = [task_counts[task] * 100 / count for task in TASKS]
    assert saved["episodes"] == len(rows) and saved["successes"] == sum(rows.values())
    assert saved["episodes_per_task"] == count and saved["seeds"] == SEEDS[:count]
    assert saved["task_successes"] == task_counts and saved["ddof"] == 0
    assert math.isclose(saved["success_rate"], sum(rows.values()) / len(rows), abs_tol=1e-12)
    assert math.isclose(saved["task_rate_mean_percent"], statistics.mean(rates), abs_tol=1e-12)
    assert math.isclose(saved["task_rate_population_sd_pp"], statistics.pstdev(rates), abs_tol=1e-12)


def archive_check(folder, frozen):
    archive = read(folder / "archive_provenance.json")
    assert archive["schema"] == "expanded1000-archive-v1" and archive["status"] == "PASS"
    assert not any(path.name == "training_state" for path in folder.rglob("*") if path.is_dir()), "Training state directory must be excluded"
    published, selected = set(), set()
    allowed = {".json", ".jsonl", ".py", ".sh", ".html", ".md", ".txt", ".patch", ".log", ".csv"}
    for row in archive["files"]:
        path = ROOT / row["published"]
        assert path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(), path
        assert "training_state" not in path.relative_to(ROOT).parts, ("excluded training state", path)
        assert path.suffix in allowed and path.stat().st_size < 50 * 1024**2, ("non-lightweight artifact", path)
        assert row["published"] not in published, path
        published.add(row["published"])
        assert sha256(path) == row["sha256"] == row["published_sha256"], path
        assert path.stat().st_size == row["bytes"] and row["source_sha256"] == row["original_sha256"], path
        if row["transformation"] == "none":
            assert row["source_sha256"] == row["sha256"], path
        else:
            assert row["transformation"] == "portable_html_links" and path.suffix == ".html" and row["link_rewrites"], path
        if row["kind"] == "frozen_source":
            logical = row["logical_source"]
            assert logical not in selected, logical
            selected.add(logical)
            assert frozen[logical] == row["expected_source_sha256"] == row["sha256"], logical
    omitted = archive.get("omitted_frozen_sources", [])
    omitted_names = {row["source"] for row in omitted}
    assert selected == set(archive["selected_frozen_sources"])
    assert len(omitted_names) == len(omitted) and not selected & omitted_names
    assert selected | omitted_names == set(frozen)
    assert all(row["reason"] and frozen[row["source"]] == row["sha256"] for row in omitted)
    for suffix in ("/train_expanded1000.py", "/prepare_expanded1000.py", "/analyze_expanded1000.py",
                   "/run_expanded1000_pipeline.py", "/collect_expanded1000.py", "/expanded1000_io.py",
                   "/export_expanded1000.py", "/task_balanced_sampler.py", "/eval_smolvla_instrumented.py"):
        assert any(path.endswith(suffix) for path in selected), ("missing direct source", suffix)
    assert archive["file_count"] == len(published)
    assert archive["copied_bytes"] == sum(row["bytes"] for row in archive["files"])
    assert archive["verified_all_frozen_source_count"] == len(frozen)
    report = archive["report"]
    assert sha256(ROOT / report["path"]) == report["published_sha256"]
    assert report["source_sha256"] == report["original_sha256"]
    return {"archived_files": len(published), "frozen_sources_checked": len(selected)}


def checkpoint_check(folder, comparison, dataset):
    model = folder / "train/checkpoints/150000/pretrained_model"
    manifest_path = model / "expanded1000_manifest.json"
    manifest, checkpoint = read(manifest_path), comparison["checkpoint"]
    assert manifest["schema"] == "expanded1000-checkpoint-v1" and manifest["training_mode"] == "official"
    assert manifest["completed_steps"] == 150000 and manifest["action_representation"] == "absolute_joint_targets_v1"
    assert manifest["initial_policy_revision"] == "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    assert manifest["initial_policy_sha256"] == "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
    assert checkpoint["checkpoint_manifest_sha256"] == sha256(manifest_path)
    for key in ("model_sha256", "config_sha256", "training_config_sha256", "processor_sha256", "stats_sha256",
                "dataset_manifest_sha256", "dataset_frames", "dataset_episodes", "retained_episodes", "additional_episodes",
                "initial_policy_sha256", "completed_steps", "resume_from_step", "resume_sampler_exact", "sampler_state"):
        assert checkpoint[key] == manifest[key], ("checkpoint identity", key)
    assert checkpoint["training_attempt"] == manifest["attempt"] == manifest["resume_from_step"] == 0
    assert manifest["resume_sampler_exact"] is True
    assert checkpoint["policy_path"] == str(Path(manifest["run_root"]) / "train/checkpoints/150000/pretrained_model")
    for filename, key in (("config.json", "config_sha256"), ("train_config.json", "training_config_sha256")):
        assert sha256(model / filename) == manifest[key], filename
    for filename, digest in manifest["processor_sha256"].items():
        if filename.endswith(".json"):
            assert sha256(model / filename) == digest, filename
    for filename in ("config.json", "train_config.json", "policy_preprocessor.json", "policy_postprocessor.json", "expanded1000_manifest.json"):
        assert sha256(ROOT / "artifacts/configs" / NAME / filename) == sha256(model / filename), filename
    config, train = read(model / "config.json"), read(model / "train_config.json")
    assert config == train["policy"] and config["chunk_size"] == config["n_action_steps"] == 50
    assert config["output_features"]["action"]["shape"] == [16] and config["use_delta_joint_actions_aloha"] is False
    assert (train["steps"], train["batch_size"], train["seed"], train["save_freq"]) == (150000, 16, 1000, 5000)
    assert train["policy"]["pretrained_path"] == manifest["initial_policy"]
    assert train["scheduler"]["num_decay_steps"] == config["scheduler_decay_steps"] == 150000
    assert train["scheduler"]["num_warmup_steps"] == config["scheduler_warmup_steps"] == 1000
    assert train["scheduler"]["type"] == "cosine_decay_with_warmup"
    assert train["scheduler"]["peak_lr"] == 1e-4 and train["scheduler"]["decay_lr"] == 2.5e-6
    baseline = read(ROOT / "artifacts/configs/baseline/train_config.json")
    allowed = {"dataset.repo_id", "dataset.root", "output_dir", "policy.pretrained_path",
               "policy.scheduler_decay_steps", "scheduler.num_decay_steps", "steps"}
    assert config_differences(train, baseline) == allowed
    audit = read(folder / "train/training_config_audit.json")
    assert audit == manifest["training_config_audit"] and audit["status"] == "PASS"
    assert audit["original_forward_loss_unchanged"] is True
    full = audit["full_config_comparison"]
    assert full["status"] == "PASS" and full["factory_action_feature_resolution_pending"] is False
    assert full["baseline_train_config_sha256"] == sha256(ROOT / "artifacts/configs/baseline/train_config.json")
    assert {row["path"] for row in full["differences"]} == allowed
    assert (manifest["dataset_episodes"], manifest["dataset_frames"], manifest["retained_episodes"], manifest["additional_episodes"]) == (1000, 453175, 500, 500)
    assert manifest["dataset_manifest_sha256"] == sha256(folder / "dataset_manifest.json")
    assert manifest["dataset_root"] == dataset["dataset_root"] == str(Path(manifest["run_root"]) / DATASET_REL)
    assert sha256(folder / DATASET_REL / "meta/stats.json") == manifest["stats_sha256"] == dataset["files"]["meta/stats.json"]["sha256"]

    state = manifest["sampler_state"]
    # Optimizer/RNG/sampler training_state files are deliberately excluded.
    # The manifest preserves their original hashes; only public records are
    # cross-checked below, without claiming those excluded files were verified.
    assert state["schema"] == state["sampler"]["schema"] == "task-balanced-frame-stream-v1"
    sampler = state["sampler"]
    assert sampler == audit["sampler"] and sampler["seed"] == 1000 and sampler["task_block_size"] == 10
    assert sampler["within_task"] == "uniform eligible frames with replacement"
    assert sampler["drop_n_first_frames"] == sampler["drop_n_last_frames"] == 0
    assert sampler["eligible_frame_counts"] == {str(i): dataset["task_frame_counts"][task] for i, task in enumerate(TASKS)}
    assert state["batch_size"] == 16 and state["consumed_samples"] == sampler["total_samples"] == 2400000
    assert state["task_sample_counts"] == [240000] * 10
    metrics = [json.loads(line) for line in (folder / "train/metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [1] + list(range(100, 150001, 100))
    for row in metrics:
        assert row["attempt"] == 0 and row["consumed_samples"] == row["step"] * 16
        assert len(row["task_sample_counts"]) == 10 and sum(row["task_sample_counts"]) == row["consumed_samples"]
        assert max(row["task_sample_counts"]) - min(row["task_sample_counts"]) <= 1
        assert len(bytes.fromhex(row["actual_index_chain_sha256"])) == 32
        assert all(math.isfinite(row[key]) for key in ("loss", "gradient_norm", "learning_rate"))
    assert metrics[-1]["actual_index_chain_sha256"] == state["actual_index_chain_sha256"]
    assert metrics[-1]["task_sample_counts"] == state["task_sample_counts"]
    assert math.isclose(metrics[-1]["learning_rate"], 2.5e-6, rel_tol=0, abs_tol=1e-15)
    training_status = read(folder / "train/training_status.json")
    assert training_status["status"] == "complete" and training_status["step"] == training_status["steps"] == 150000
    assert training_status["task_sampling"] == state
    return manifest


def dataset_check(folder):
    data, validation = read(folder / "dataset_manifest.json"), read(folder / "dataset_validation.json")
    parent_folder = RESULTS / "drawer_clearance_balanced"
    parent = read(parent_folder / "dataset_manifest.json")
    assert data["schema"] == "expanded1000-dataset-v1" and data["status"] == validation["status"] == "PASS"
    assert sha256(folder / "dataset_validation.json") == data["validation_sha256"]
    assert sha256(folder / "collection_manifest.json") == data["collection_manifest_sha256"]
    assert sha256(parent_folder / "dataset_manifest.json") == data["retained_parent_manifest_sha256"]
    for key, expected in (("episodes", 1000), ("frames", 453175), ("tasks", 10), ("fps", 15),
                          ("retained_episodes", 500), ("additional_episodes", 500)):
        assert data[key] == validation[key] == expected, key
    assert data["state_dim"] == data["action_dim"] == 16 and data["action_representation"] == "absolute_joint_targets_v1"
    assert data["source_modified"] is validation["source_modified"] is False
    for key in ("numeric_arrays_exact_to_sources", "episode_indices_and_task_mapping_match", "video_references_and_durations_valid",
                "retained_500_exact_provenance", "retained_500_numeric_exact_to_parent"):
        assert validation[key] is True, key
    assert data["retained_500_exact_provenance"] is True and validation["retained_frames_checked"] == parent["frames"] == 226547
    assert (data["training_seed_start"], data["training_seed_stop_exclusive"], data["excluded_pilot_seed_range"]) == (100, 400, [9000, 9015])
    assert data["task_index_to_task"] == {str(i): task for i, task in enumerate(TASKS)}
    rows = data["provenance"]
    assert len(rows) == 1000 and [row["episode_index"] for row in rows] == list(range(1000))
    collection = read(folder / "collection_manifest.json")
    assert collection["status"] == "complete" and set(collection["tasks"]) == set(TASKS)
    run = Path(data["dataset_root"])
    for _ in Path(DATASET_REL).parts:
        run = run.parent
    offset, retained = 0, []
    for task in TASKS:
        task_rows = [row for row in rows if row["task"] == task]
        assert len(task_rows) == len({row["raw_episode_id"] for row in task_rows}) == len({row["seed"] for row in task_rows}) == 100
        ranges = []
        for row in task_rows:
            assert row["frames"] > 0
            ranges.append([offset, offset + row["frames"]]); offset += row["frames"]
        assert data["task_episode_indices"][task] == [row["episode_index"] for row in task_rows]
        assert data["task_frame_ranges"][task] == ranges and data["task_frame_counts"][task] == sum(row["frames"] for row in task_rows)
        old = [row for row in task_rows if row["origin"] == "retained_latest500"]
        added = [row for row in task_rows if row["origin"] == "additional_same_strategy"]
        assert len(old) == len(added) == 50
        for row in old:
            parent_row = parent["provenance"][row["parent_episode_index"]]
            assert row["parent_provenance"] == parent_row
            for key in ("task", "source_dataset", "source_episode_index", "raw_episode_id", "seed", "frames", "commit_path", "commit_sha256"):
                assert row[key] == parent_row[key], (task, key)
            retained.append(row["parent_episode_index"])
        accepted_rows = collection["tasks"][task]["episodes"]
        accepted = {row["seed"]: row for row in accepted_rows}
        assert len(accepted_rows) == len(accepted) == 50 and set(accepted) == {row["seed"] for row in added}
        for row in added:
            assert 100 <= row["seed"] < 400
            saved = accepted[row["seed"]]
            assert saved["success_original"] is saved["strategy_valid"] is True
            assert saved["raw_episode_id"] == row["raw_episode_id"] and saved["dataset_directory"] == row["source_dataset"]
            commit_path = folder / Path(row["commit_path"]).relative_to(run)
            assert sha256(commit_path) == row["commit_sha256"] == saved["commit_sha256"]
            commit = read(commit_path)
            assert commit["status"] == "PASS" and commit["strategy_report"]["passed"] is True
            assert (commit["task"], commit["seed"], commit["frames"]) == (task, row["seed"], row["frames"])
            receipt = saved["validation_receipt"]
            receipt_path = folder / Path(receipt["path"]).relative_to(run)
            assert sha256(receipt_path) == receipt["sha256"] == commit["validation_sha256"]
            checked = read(receipt_path)
            assert checked["episodes"] == 1 and checked["frames"] == row["frames"]
            assert checked["numeric_arrays_exact_to_raw"] is checked["all_video_frame_counts_match"] is True
            assert checked["max_raw_to_video_mse"] < 50
    assert offset == 453175 and sorted(retained) == list(range(500))
    return data


def verify_expanded1000(base, entry):
    folder = RESULTS / NAME
    comparison, status = read(folder / "analysis/comparison.json"), read(folder / "status.json")
    assert comparison["schema"] == "expanded1000-150k-comparison-v1"
    assert comparison["status"] == status["status"] == entry["status"] == "complete"
    assert status["evaluation"]["evaluated"] == 500 and status["evaluation"]["successes"] == 438
    right, parent = outcomes(folder / "eval"), outcomes(RESULTS / "drawer_clearance_balanced/eval")
    assert set(right) == {(task, seed) for task in TASKS for seed in SEEDS}
    assert totals(right) == {"episodes": 500, "successes": 438}
    first25 = {k: v for k, v in right.items() if k[1] < 100025}
    aggregate_check(right, comparison["full_evaluation"], 50)
    aggregate_check(first25, comparison["first25_evaluation"], 25)
    assert comparison["combined"] == comparison["full_evaluation"]
    parent_pair = check_paired(parent, first25, comparison["parent_paired250"], "expanded1000 parent250")
    baseline_pair = check_paired(base, right, comparison["baseline_paired500"], "expanded1000 baseline500")
    assert (parent_pair["control_successes"], parent_pair["candidate_successes"], parent_pair["failure_to_success"], parent_pair["success_to_failure"]) == (213, 219, 24, 18)
    assert (baseline_pair["control_successes"], baseline_pair["candidate_successes"], baseline_pair["failure_to_success"], baseline_pair["success_to_failure"]) == (274, 438, 184, 20)
    assert comparison["reference"]["parent_comparison_sha256"] == sha256(RESULTS / "drawer_clearance_balanced/analysis/comparison.json")
    assert comparison["reference"]["parent_available_episodes"] == 250 and comparison["reference"]["original_baseline_available_episodes"] == 500
    assert comparison["protocol"] == read(folder / "experiment_protocol.json")
    assert comparison["protocol_sha256"] == sha256(folder / "experiment_protocol.json")
    dataset = dataset_check(folder)
    identity = checkpoint_check(folder, comparison, dataset)
    assert status["training"]["task_sampling"] == identity["sampler_state"]
    frozen = read(folder / "immutable_manifest.json")["source_sha256"]
    validations = {row["task"]: row for row in comparison["validation"]}
    assert len(comparison["validation"]) == 10 and set(validations) == set(comparison["tasks"]) == set(TASKS)
    failure_totals = {label: Counter() for label in ("parent100k_first25", "original_baseline50", "expanded150k50", "expanded150k_first25")}
    failure_sources = dict(parent100k_first25=parent, original_baseline50=base, expanded150k50=right, expanded150k_first25=first25)
    for task in TASKS:
        task_dir = folder / "eval" / task
        episodes, summary = read(task_dir / "episodes.json"), read(task_dir / "summary.json")
        metadata, receipt = read(task_dir / "evaluation_manifest.json"), read(task_dir / "validation.json")
        assert [row["seed"] for row in episodes] == SEEDS
        assert all(row["task"] == task and row["chunk_size"] == row["n_action_steps"] == 50 for row in episodes)
        assert summary["task"] == metadata["task"] == receipt["task"] == task
        assert summary["episodes"] == receipt["episodes"] == 50
        assert summary["successes"] == receipt["successes"] == sum(row["success"] for row in episodes)
        assert summary["chunk_size"] == summary["n_action_steps"] == metadata["chunk_size"] == metadata["n_action_steps"] == 50
        assert summary["seeds"] == [SEEDS[0], SEEDS[-1]] and metadata["seeds"] == SEEDS
        assert metadata["fps"] == 15 and metadata["source_sha256"] == frozen
        assert summary["policy_path"] == metadata["policy_path"] == comparison["checkpoint"]["policy_path"]
        assert summary["horizon_steps"] == metadata["horizon_steps"] == read(RESULTS / "baseline" / task / "summary.json")["horizon_steps"]
        assert receipt == validations[task] and receipt["status"] == "PASS" and receipt["checkpoint"] == comparison["checkpoint"]
        assert [row["seed"] for row in receipt["episode_checks"]] == SEEDS
        for filename in ("summary", "episodes", "evaluation_manifest"):
            assert sha256(task_dir / (filename + ".json")) == receipt[filename + "_sha256"], (task, filename)
        for key in ("model_sha256", "config_sha256", "processor_sha256", "checkpoint_manifest_sha256"):
            assert metadata[key] == comparison["checkpoint"][key], (task, key)
        sub = lambda rows: {k: v for k, v in rows.items() if k[0] == task}
        task_report = comparison["tasks"][task]
        assert task_report["full_evaluation"] == dict(episodes=50, successes=sum(sub(right).values()), success_rate=sum(sub(right).values()) / 50)
        check_paired(sub(parent), sub(first25), task_report["parent_paired25"], (task, "parent"))
        check_paired(sub(base), sub(right), task_report["baseline_paired50"], (task, "baseline"))
        for label, source in failure_sources.items():
            details = task_report["failure_details"][label]
            keys = [(row["task"], row["seed"]) for row in details]
            expected = {k for k, success in sub(source).items() if not success}
            assert len(keys) == len(set(keys)) and set(keys) == expected, (task, label)
            counts = Counter(row["stage"] for row in details)
            assert dict(counts) == task_report["failure_stages"][label]
            failure_totals[label].update(counts)
    for group, labels in (("parent_paired250", ("parent100k_first25", "expanded150k_first25")),
                          ("baseline_paired500", ("original_baseline50", "expanded150k50"))):
        for label in labels:
            assert dict(failure_totals[label]) == comparison["failure_stages"][group][label]
            assert sum(failure_totals[label].values()) == sum(not v for v in failure_sources[label].values())
    for key, expected in {"episodes": 500, "successes": 438, "training_steps": 150000, "training_episodes": 1000,
                          "training_frames": 453175, "batch_size": 16, "training_seed": 1000, "chunk_size": 50,
                          "n_action_steps": 50, "action_representation": "absolute_joint_targets_v1",
                          "model_sha256": identity["model_sha256"]}.items():
        assert entry[key] == expected, ("summary", key)
    assert ROOT / entry["paired_evidence"] == folder / "analysis/comparison.json"
    assert entry["comparison_sha256"] == sha256(folder / "analysis/comparison.json")
    for key in ("parent_paired250", "baseline_paired500"):
        if key in entry:
            assert entry[key] == comparison[key]
    assert entry["full_evaluation"] == comparison["full_evaluation"]
    summary_tasks = {row["task"]: row for row in entry["task_pairs"]}
    assert len(entry["task_pairs"]) == 10 and set(summary_tasks) == set(TASKS)
    for task, row in summary_tasks.items():
        for key in ("parent_paired25", "baseline_paired50"):
            assert row[key] == comparison["tasks"][task][key], ("summary", task, key)
    for key, expected in (("success_rate", .876), ("scheduler_decay_steps", 150000), ("scheduler_warmup_steps", 1000),
                          ("training_samples", 2400000), ("training_samples_per_task", 240000),
                          ("dataset_manifest_sha256", identity["dataset_manifest_sha256"]), ("stats_sha256", identity["stats_sha256"])):
        assert entry[key] == expected, ("summary", key)
    counts = archive_check(folder, frozen)
    return {**totals(right), "parent_paired250": parent_pair, "baseline_paired500": baseline_pair,
            "training_episodes": 1000, "training_frames": 453175, "sampled_anchors": 2400000,
            "task_sample_counts": [240000] * 10, "failure_stages": dict(failure_totals["expanded150k50"]), **counts,
            "excluded_model_weights_checked": False, "excluded_dataset_samples_checked": False,
            "excluded_training_state_files_checked": False,
            "physics_predicates_revalidated": False, "sample_stream_reconstructed": False}


if __name__ == "__main__":
    entries = {row["id"]: row for row in read(RESULTS / "experiment_summary.json")["experiments"]}
    print(json.dumps(verify_expanded1000(outcomes(RESULTS / "baseline"), entries[NAME]), indent=2))
