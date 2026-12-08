#!/usr/bin/env python3
"""CPU-only audit of published episode outcomes, paired results and local links.

Uses only the Python standard library. It does not reconstruct simulator
success predicates, inspect private trajectories or execute archived runners.
"""
import ast
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/results"

def read(path):
    return json.loads(path.read_text())

def outcomes(folder, pattern="T*/episodes.json"):
    rows = {}
    for file in sorted(folder.glob(pattern)):
        for row in read(file):
            key = (row["task"], row["seed"])
            assert key not in rows, (file, key, "duplicate episode")
            assert type(row["success"]) is bool, (file, key)
            rows[key] = row["success"]
    assert rows, (folder, pattern, "no episode summaries")
    return rows

def totals(rows):
    return {"episodes": len(rows), "successes": sum(rows.values())}

def paired(left, right):
    assert left.keys() == right.keys(), "paired task/seed mismatch"
    fs = sum(not left[k] and right[k] for k in left)
    sf = sum(left[k] and not right[k] for k in left)
    n = fs + sf
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fs, sf) + 1)) / 2**n) if n else 1.0
    return dict(episodes=len(left), control_successes=sum(left.values()),
                candidate_successes=sum(right.values()), failure_to_success=fs,
                success_to_failure=sf, mcnemar_exact_two_sided_p=p)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_paired(left, right, saved, label):
    measured = paired(left, right)
    for key, value in measured.items():
        field = "baseline_successes" if key == "control_successes" else key
        assert math.isclose(value, saved[field], rel_tol=0, abs_tol=1e-12), (label, field)
    for key, value in {
        "baseline_rate": measured["control_successes"] / len(left),
        "candidate_rate": measured["candidate_successes"] / len(right),
        "difference_pp": 100 * (measured["candidate_successes"] - measured["control_successes"]) / len(left),
    }.items():
        assert math.isclose(value, saved[key], rel_tol=0, abs_tol=1e-12), (label, key)
    return measured

def verify_strategy_replacement(base, entry):
    """Check public evidence only; excluded weights/data are not reconstructed."""
    folder = RESULTS / "strategy_replacement"
    tasks = {f"T{i}" for i in range(1, 11)}
    changed = {"T3", "T4", "T7", "T10"}
    seeds = list(range(100000, 100025))
    comparison = read(folder / "analysis/comparison.json")
    status = read(folder / "status.json")
    assert status["status"] == comparison["status"] == entry["status"] == "complete"
    right = outcomes(folder / "eval")
    assert set(right) == {(task, seed) for task in tasks for seed in seeds}
    assert totals(right) == {"episodes": 250, "successes": 147}
    assert status["evaluation"]["evaluated"] == 250 and status["evaluation"]["successes"] == 147
    left = {key: base[key] for key in right}
    measured = check_paired(left, right, comparison["combined"], "strategy replacement overall")
    check_paired(left, right, entry["paired"], "strategy replacement summary")
    assert set(comparison["tasks"]) == tasks
    assert set(comparison["groups"]) == {"changed4", "retained6"}
    group_results = {}
    for group, selected in (("changed4", changed), ("retained6", tasks - changed)):
        subleft = {k: v for k, v in left.items() if k[0] in selected}
        subright = {k: v for k, v in right.items() if k[0] in selected}
        group_results[group] = check_paired(subleft, subright, comparison["groups"][group], group)
        check_paired(subleft, subright, entry["groups"][group], ("summary", group))
    assert (group_results["changed4"]["candidate_successes"],
            group_results["retained6"]["candidate_successes"]) == (53, 94)

    # The model itself and processor tensors are deliberately not distributed.
    # Check their recorded identities agree, and hash the published JSON/config bytes.
    checkpoint_dir = folder / "train/checkpoints/025000/pretrained_model"
    identity_path = checkpoint_dir / "strategy_replacement_manifest.json"
    identity = read(identity_path)
    checkpoint = comparison["checkpoint"]
    assert identity["schema"] == "strategy-replacement-checkpoint-v1"
    assert identity["training_mode"] == "official" and identity["completed_steps"] == 25000
    assert identity["action_representation"] == "absolute_joint_targets_v1"
    assert identity["initial_policy_revision"] == "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    assert identity["initial_policy_sha256"] == "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
    assert checkpoint["checkpoint_manifest_sha256"] == sha256(identity_path)
    for key in ("model_sha256", "config_sha256", "training_config_sha256", "processor_sha256",
                "stats_sha256", "dataset_manifest_sha256", "dataset_frames", "initial_policy_sha256"):
        assert checkpoint[key] == identity[key], ("checkpoint identity", key)
    assert checkpoint["training_attempt"] == identity["attempt"] == 0
    assert checkpoint["resume_from_step"] == identity["resume_from_step"] == 0
    assert checkpoint["policy_path"] == str(Path(identity["run_root"]) / "train/checkpoints/025000/pretrained_model")
    for filename, field in (("config.json", "config_sha256"), ("train_config.json", "training_config_sha256")):
        assert sha256(checkpoint_dir / filename) == identity[field], filename
    for filename, digest in identity["processor_sha256"].items():
        if filename.endswith(".json"):
            assert sha256(checkpoint_dir / filename) == digest, filename
    for filename, digest in identity["training_state_sha256"].items():
        if filename.endswith(".json"):
            assert sha256(checkpoint_dir.parent / "training_state" / filename) == digest, filename
    config = read(checkpoint_dir / "config.json")
    train = read(checkpoint_dir / "train_config.json")
    assert config["chunk_size"] == config["n_action_steps"] == 50
    assert config["output_features"]["action"]["shape"] == [16]
    assert config["use_delta_joint_actions_aloha"] is False
    assert (train["steps"], train["batch_size"], train["seed"], train["save_freq"]) == (25000, 16, 1000, 5000)
    assert train["policy"]["pretrained_path"] == identity["initial_policy"]
    audit = read(folder / "train/training_config_audit.json")
    assert audit == identity["training_config_audit"]
    assert audit["status"] == "PASS" and audit["original_forward_loss_unchanged"] is True
    protocol = read(folder / "experiment_protocol.json")
    assert protocol == comparison["protocol"]
    assert sha256(folder / "experiment_protocol.json") == comparison["protocol_sha256"]

    # Validate composition metadata and bind each replacement to its acceptance receipt.
    dataset = read(folder / "dataset_manifest.json")
    validation = read(folder / "dataset_validation.json")
    collection = read(folder / "collection_manifest.json")
    assert sha256(folder / "dataset_manifest.json") == identity["dataset_manifest_sha256"]
    assert sha256(folder / "dataset_validation.json") == dataset["validation_sha256"]
    assert sha256(folder / "collection_manifest.json") == dataset["collection_manifest_sha256"]
    assert dataset["status"] == validation["status"] == "PASS" and collection["status"] == "complete"
    for key, expected in (("episodes", 500), ("frames", 215641), ("tasks", 10), ("fps", 15),
                          ("original_episodes", 300), ("replacement_episodes", 200)):
        assert dataset[key] == validation[key] == expected, key
    assert (identity["dataset_episodes"], identity["dataset_frames"], identity["original_episodes"],
            identity["replacement_episodes"]) == (500, 215641, 300, 200)
    assert set(dataset["replaced_tasks"]) == set(collection["tasks"]) == changed
    assert dataset["state_dim"] == dataset["action_dim"] == 16
    assert dataset["action_representation"] == identity["action_representation"]
    assert dataset["source_modified"] is validation["source_modified"] is False
    for key in ("numeric_arrays_exact_to_sources", "episode_indices_and_task_mapping_match",
                "video_references_and_durations_valid"):
        assert validation[key] is True, key
    stats = folder / "datasets/merged/RBY1-T1-T10-StrategyReplacement/meta/stats.json"
    assert sha256(stats) == identity["stats_sha256"] == dataset["files"]["meta/stats.json"]["sha256"]
    provenance = dataset["provenance"]
    assert [row["episode_index"] for row in provenance] == list(range(500))
    assert sum(row["frames"] for row in provenance) == 215641
    assert set(row["task"] for row in provenance) == tasks
    source_run = Path(identity["run_root"])
    for task in tasks:
        rows = [row for row in provenance if row["task"] == task]
        assert len(rows) == len({row["raw_episode_id"] for row in rows}) == 50
        expected_origin = "strategy_replacement" if task in changed else "original"
        assert all(row["origin"] == expected_origin and row["frames"] > 0 for row in rows)
        if task not in changed:
            assert sorted(row["source_episode_index"] for row in rows) == list(range(50))
            continue
        accepted = collection["tasks"][task]["episodes"]
        assert len(accepted) == len({row["seed"] for row in accepted}) == 50
        accepted = {row["seed"]: row for row in accepted}
        assert {row["seed"] for row in rows} == set(accepted)
        for row in rows:
            saved = accepted[row["seed"]]
            assert saved["success_original"] is saved["strategy_valid"] is True
            assert saved["raw_episode_id"] == row["raw_episode_id"]
            assert saved["dataset_directory"] == row["source_dataset"]
            assert saved["commit_path"] == row["commit_path"]
            commit_file = folder / Path(row["commit_path"]).relative_to(source_run)
            assert sha256(commit_file) == row["commit_sha256"] == saved["commit_sha256"]
            commit = read(commit_file)
            assert commit["status"] == "PASS" and commit["strategy_report"]["passed"] is True
            assert (commit["task"], commit["seed"], commit["frames"]) == (task, row["seed"], row["frames"])
            receipt = saved["validation_receipt"]
            assert sha256(folder / Path(receipt["path"]).relative_to(source_run)) == receipt["sha256"] == commit["validation_sha256"]

    # Validate all task outcomes, metadata and the saved post-evaluation receipts.
    frozen = read(folder / "immutable_manifest.json")["source_sha256"]
    validations = {row["task"]: row for row in comparison["validation"]}
    summary_pairs = {row["task"]: row["paired"] for row in entry["task_pairs"]}
    assert len(comparison["validation"]) == len(entry["task_pairs"]) == 10
    assert set(validations) == set(summary_pairs) == tasks
    for task in tasks:
        sub = folder / "eval" / task
        episodes, summary = read(sub / "episodes.json"), read(sub / "summary.json")
        metadata, receipt = read(sub / "evaluation_manifest.json"), read(sub / "validation.json")
        assert [row["seed"] for row in episodes] == seeds
        assert all(row["task"] == task and row["chunk_size"] == row["n_action_steps"] == 50 for row in episodes)
        assert summary["task"] == metadata["task"] == receipt["task"] == task
        assert summary["episodes"] == receipt["episodes"] == 25
        assert summary["successes"] == receipt["successes"] == sum(row["success"] for row in episodes)
        assert summary["chunk_size"] == summary["n_action_steps"] == metadata["chunk_size"] == metadata["n_action_steps"] == 50
        assert summary["seeds"] == [seeds[0], seeds[-1]] and metadata["seeds"] == seeds
        assert metadata["fps"] == 15 and metadata["source_sha256"] == frozen
        assert summary["policy_path"] == metadata["policy_path"] == checkpoint["policy_path"]
        assert summary["horizon_steps"] == metadata["horizon_steps"] == read(RESULTS / "baseline" / task / "summary.json")["horizon_steps"]
        assert receipt == validations[task] and receipt["status"] == "PASS"
        assert receipt["checkpoint"] == checkpoint
        assert [row["seed"] for row in receipt["episode_checks"]] == seeds
        for filename in ("summary", "episodes", "evaluation_manifest"):
            assert sha256(sub / (filename + ".json")) == receipt[filename + "_sha256"], (task, filename)
        for key in ("model_sha256", "config_sha256", "processor_sha256", "checkpoint_manifest_sha256"):
            assert metadata[key] == checkpoint[key], (task, key)
        for filename in ("summary", "episodes"):
            assert sha256(RESULTS / "baseline" / task / (filename + ".json")) == comparison["historical_baseline"]["artifacts"][task][filename + "_sha256"]
        subleft = {k: v for k, v in left.items() if k[0] == task}
        subright = {k: v for k, v in right.items() if k[0] == task}
        check_paired(subleft, subright, comparison["tasks"][task]["paired"], task)
        check_paired(subleft, subright, summary_pairs[task], ("summary", task))
        assert comparison["tasks"][task]["demonstration_group"] == ("changed4" if task in changed else "retained6")
    for key, value in {"episodes": 250, "successes": 147, "training_steps": 25000,
                       "training_episodes": 500, "training_frames": 215641, "batch_size": 16,
                       "training_seed": 1000, "chunk_size": 50, "n_action_steps": 50,
                       "action_representation": identity["action_representation"],
                       "model_sha256": identity["model_sha256"]}.items():
        assert entry[key] == value, ("summary", key)
    assert ROOT / entry["paired_evidence"] == folder / "analysis/comparison.json"
    assert entry["comparison_sha256"] == sha256(folder / "analysis/comparison.json")

    # Hash every selected source/evidence file without relying on machine-local paths.
    archive = read(folder / "archive_provenance.json")
    assert archive["schema"] == "strategy-replacement-archive-v1" and archive["status"] == "PASS"
    published, selected = set(), set()
    for row in archive["files"]:
        path = ROOT / row["published"]
        assert path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(), path
        assert row["published"] not in published and row["transformation"] == "none", path
        published.add(row["published"])
        assert path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"], path
        if row["kind"] == "frozen_source":
            logical = row["logical_source"]
            assert logical not in selected, logical
            selected.add(logical)
            assert frozen[logical] == row["expected_source_sha256"] == row["sha256"], logical
    omitted = archive["omitted_frozen_sources"]
    omitted_names = {row["source"] for row in omitted}
    assert len(omitted_names) == len(omitted) and not selected & omitted_names
    assert selected == set(archive["selected_frozen_sources"])
    assert selected | omitted_names == set(frozen)
    assert all(row["reason"] and frozen[row["source"]] == row["sha256"] for row in omitted)
    required = (
        "vla/run_strategy_replacement_v3.py", "vla/run_strategy_replacement_v2.py",
        "vla/run_strategy_replacement_pipeline.py", "vla/train_strategy_replacement.py",
        "vla/prepare_strategy_replacement.py", "vla/analyze_strategy_replacement.py",
        "vla/export_strategy_episode.py", "vla/strategy_replacement_io.py", "vla/verify_merged_oracles.py",
        "vla_lab/scripts/collect_strategy_replacement.py", "vla_lab/scripts/collect_strategy_replacement_v2.py",
        "vla_lab/scripts/collect_strategy_replacement_v3.py", "vla_lab/scripts/oracle_strategy_drawer.py",
        "vla_lab/scripts/oracle_strategy_drawer_v2.py", "vla_lab/scripts/oracle_strategy_drawer_v3.py",
        "vla_lab/scripts/oracle_strategy_pickplace.py", "vla_lab/scripts/oracle.py", "vla_lab/scripts/sim_env.py",
        "vla_lab/scripts/eval_smolvla_instrumented.py", "vla_lab/scripts/eval_diagnostics.py",
        "scripts/success_original.py", "scripts/vendor/original_predicates.py",
        "scripts/export_keyboard_episode.py", "scripts/validate_keyboard_dataset.py",
        "lerobot/scripts/lerobot_train.py", "lerobot/policies/smolvla/modeling_smolvla.py",
        "lerobot/policies/smolvla/processor_smolvla.py", "lerobot/policies/smolvla/smolvlm_with_expert.py",
        "lerobot/datasets/factory.py", "lerobot/datasets/aggregate.py", "lerobot/datasets/lerobot_dataset.py",
    )
    for suffix in required:
        assert any(path.endswith("/" + suffix) for path in selected), ("required frozen source", suffix)
    assert archive["file_count"] == len(published)
    assert archive["copied_bytes"] == sum(row["bytes"] for row in archive["files"])
    assert archive["verified_all_frozen_source_count"] == len(frozen)
    assert sha256(ROOT / archive["report"]["published"]) == archive["report"]["sha256"]
    return {**measured, "groups": group_results, "training_episodes": 500, "training_frames": 215641,
            "archived_files": len(published), "frozen_sources_checked": len(selected),
            "excluded_model_weights_checked": False, "excluded_dataset_samples_checked": False}

def verify_drawer_archive(folder, frozen):
    """Verify portable copies against their own receipt, not original host paths."""
    archive = read(folder / "archive_provenance.json")
    assert archive["schema"] == "drawer-training-archive-v1" and archive["status"] == "PASS"
    published, selected = set(), set()
    for row in archive["files"]:
        path = ROOT / row["published"]
        assert path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(), path
        assert row["published"] not in published, path
        published.add(row["published"])
        assert path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"] == row["published_sha256"], path
        if row["transformation"] == "none":
            assert row["source_sha256"] == row["sha256"], path
        else:
            assert row["transformation"] == "portable_html_links" and path.suffix == ".html", path
            assert row["link_rewrites"] and re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]), path
        if row["kind"] == "frozen_source":
            logical = row["logical_source"]
            assert logical not in selected, logical
            selected.add(logical)
            assert frozen[logical] == row["expected_source_sha256"] == row["sha256"], logical
        elif row["kind"] == "analysis_frozen_source":
            assert row["expected_source_sha256"] == row["sha256"], path
    assert selected == set(archive["selected_frozen_sources"])
    omitted = archive["omitted_frozen_sources"]
    omitted_names = {row["source"] for row in omitted}
    assert len(omitted_names) == len(omitted) and not selected & omitted_names
    assert selected | omitted_names == set(frozen)
    assert all(row["reason"] and frozen[row["source"]] == row["sha256"] for row in omitted)
    assert archive["file_count"] == len(published)
    assert archive["copied_bytes"] == sum(row["bytes"] for row in archive["files"])
    check = archive["validation"]
    assert check["status"] == "PASS" and check["all_expected_frozen_sources_verified"] == len(frozen)
    assert check["evaluation_tasks"] == 10 and check["evaluation_episodes"] == 250
    assert check["comparison_sha256"] == sha256(folder / "analysis/comparison.json")
    return {"archived_files": len(published), "frozen_sources_checked": len(selected)}

def config_differences(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys(), ("configuration keys", prefix)
        result = set()
        for key in left:
            result |= config_differences(left[key], right[key], f"{prefix}.{key}".strip("."))
        return result
    return set() if left == right else {prefix}

def verify_drawer_training(folder, steps, successes, entry):
    """Audit recorded training/data identities and all public evaluation receipts."""
    tasks, seeds = {f"T{i}" for i in range(1, 11)}, list(range(100000, 100025))
    comparison = read(folder / "analysis/comparison.json")
    status = read(folder / "status.json")
    assert status["status"] == comparison["status"] == entry["status"] == "complete"
    assert status["evaluation"]["evaluated"] == 250 and status["evaluation"]["successes"] == successes
    right = outcomes(folder / "eval")
    assert set(right) == {(task, seed) for task in tasks for seed in seeds}
    assert totals(right) == {"episodes": 250, "successes": successes}
    kind = "drawer_clearance_balanced" if steps == 100000 else "drawer_budget25k"
    checkpoint_dir = folder / f"train/checkpoints/{steps:06d}/pretrained_model"
    identity_path = checkpoint_dir / f"{kind}_manifest.json"
    identity, checkpoint = read(identity_path), comparison["checkpoint"]
    assert identity["schema"] == kind.replace("_", "-") + "-checkpoint-v1"
    assert comparison["schema"] == kind.replace("_", "-") + "-paired-comparison-v1"
    assert identity["training_mode"] == "official" and identity["completed_steps"] == steps
    assert identity["action_representation"] == "absolute_joint_targets_v1"
    assert identity["initial_policy_revision"] == "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    assert identity["initial_policy_sha256"] == "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
    assert checkpoint["checkpoint_manifest_sha256"] == sha256(identity_path)
    for key in ("model_sha256", "config_sha256", "training_config_sha256", "processor_sha256",
                "stats_sha256", "dataset_manifest_sha256", "dataset_frames", "initial_policy_sha256",
                "completed_steps", "sampler_state", "resume_from_step", "resume_sampler_exact"):
        assert checkpoint[key] == identity[key], (folder.name, "checkpoint", key)
    assert checkpoint["training_attempt"] == identity["attempt"] == identity["resume_from_step"] == 0
    assert checkpoint["policy_path"] == str(Path(identity["run_root"]) / f"train/checkpoints/{steps:06d}/pretrained_model")
    for filename, field in (("config.json", "config_sha256"), ("train_config.json", "training_config_sha256")):
        assert sha256(checkpoint_dir / filename) == identity[field], filename
    for filename, digest in identity["processor_sha256"].items():
        if filename.endswith(".json"):
            assert sha256(checkpoint_dir / filename) == digest, filename
    for filename, digest in identity["training_state_sha256"].items():
        if filename.endswith(".json"):
            assert sha256(checkpoint_dir.parent / "training_state" / filename) == digest, filename
    config, train = read(checkpoint_dir / "config.json"), read(checkpoint_dir / "train_config.json")
    assert config["chunk_size"] == config["n_action_steps"] == 50
    assert config["output_features"]["action"]["shape"] == [16]
    assert config["use_delta_joint_actions_aloha"] is False
    assert (train["steps"], train["batch_size"], train["seed"], train["save_freq"]) == (steps, 16, 1000, 5000)
    assert train["policy"]["pretrained_path"] == identity["initial_policy"]
    assert train["policy"]["scheduler_decay_steps"] == train["scheduler"]["num_decay_steps"] == steps
    assert train["policy"]["scheduler_warmup_steps"] == train["scheduler"]["num_warmup_steps"] == 1000
    assert train["optimizer"] == dict(type="adamw", lr=1e-4, weight_decay=1e-10,
                                      grad_clip_norm=10.0, betas=[0.9, 0.95], eps=1e-8)
    assert train["scheduler"]["type"] == "cosine_decay_with_warmup"
    assert train["scheduler"]["peak_lr"] == 1e-4 and train["scheduler"]["decay_lr"] == 2.5e-6
    assert all(config[key] is True for key in ("freeze_vision_encoder", "train_expert_only", "train_state_proj"))
    audit = read(folder / "train/training_config_audit.json")
    assert audit == identity["training_config_audit"] and audit["status"] == "PASS"
    assert audit["original_forward_loss_unchanged"] is True
    assert comparison["protocol"] == read(folder / "experiment_protocol.json")
    assert comparison["protocol_sha256"] == sha256(folder / "experiment_protocol.json")

    dataset, validation = read(folder / "dataset_manifest.json"), read(folder / "dataset_validation.json")
    assert sha256(folder / "dataset_manifest.json") == identity["dataset_manifest_sha256"]
    assert sha256(folder / "dataset_validation.json") == dataset["validation_sha256"]
    assert dataset["status"] == validation["status"] == "PASS"
    assert dataset["episodes"] == validation["episodes"] == identity["dataset_episodes"] == 500
    assert dataset["frames"] == validation["frames"] == identity["dataset_frames"] == 226547
    assert dataset["retained_episodes"] == identity["retained_episodes"] == 400
    assert dataset["replacement_episodes"] == identity["replacement_episodes"] == 100
    assert dataset["tasks"] == 10 and dataset["fps"] == 15 and set(dataset["replaced_tasks"]) == {"T4", "T7"}
    assert dataset["state_dim"] == dataset["action_dim"] == 16
    assert dataset["action_representation"] == identity["action_representation"]
    assert dataset["source_modified"] is validation["source_modified"] is False
    stats = folder / "datasets/merged/RBY1-T1-T10-DrawerClearanceBalanced/meta/stats.json"
    assert sha256(stats) == identity["stats_sha256"] == dataset["files"]["meta/stats.json"]["sha256"]
    provenance = dataset["provenance"]
    assert [row["episode_index"] for row in provenance] == list(range(500))
    assert sum(row["frames"] for row in provenance) == 226547
    assert dataset["task_index_to_task"] == {str(i - 1): f"T{i}" for i in range(1, 11)}
    offset = 0
    for task in (f"T{i}" for i in range(1, 11)):
        rows = [row for row in provenance if row["task"] == task]
        assert len(rows) == len({row["raw_episode_id"] for row in rows}) == 50
        origin = "drawer_clearance" if task in {"T4", "T7"} else "retained_strategy_v3"
        assert all(row["origin"] == origin and row["frames"] > 0 for row in rows)
        assert dataset["task_episode_indices"][task] == [row["episode_index"] for row in rows]
        ranges = []
        for row in rows:
            ranges.append([offset, offset + row["frames"]]); offset += row["frames"]
        assert dataset["task_frame_ranges"][task] == ranges
        assert dataset["task_frame_counts"][task] == sum(row["frames"] for row in rows)

    state = identity["sampler_state"]
    assert state == read(checkpoint_dir.parent / "training_state/task_balanced_sampler_state.json")
    assert state["schema"] == state["sampler"]["schema"] == "task-balanced-frame-stream-v1"
    sampler = state["sampler"]
    assert sampler["seed"] == 1000 and sampler["task_block_size"] == 10
    assert sampler["within_task"] == "uniform eligible frames with replacement"
    assert sampler["drop_n_first_frames"] == sampler["drop_n_last_frames"] == 0
    assert sampler["eligible_frame_counts"] == {str(i - 1): dataset["task_frame_counts"][f"T{i}"] for i in range(1, 11)}
    assert state["batch_size"] == 16 and state["consumed_samples"] == sampler["total_samples"] == steps * 16
    assert state["task_sample_counts"] == [steps * 16 // 10] * 10
    metrics_list = [json.loads(line) for line in (folder / "train/metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics_list] == [1] + list(range(100, steps + 1, 100))
    for row in metrics_list:
        assert row["attempt"] == 0 and row["consumed_samples"] == row["step"] * 16
        assert len(row["task_sample_counts"]) == 10 and sum(row["task_sample_counts"]) == row["consumed_samples"]
        assert max(row["task_sample_counts"]) - min(row["task_sample_counts"]) <= 1
        assert re.fullmatch(r"[0-9a-f]{64}", row["actual_index_chain_sha256"])
        assert all(math.isfinite(row[key]) for key in ("loss", "gradient_norm", "learning_rate"))
    assert metrics_list[-1]["actual_index_chain_sha256"] == state["actual_index_chain_sha256"]
    assert metrics_list[-1]["task_sample_counts"] == state["task_sample_counts"]
    assert math.isclose(metrics_list[-1]["learning_rate"], 2.5e-6, rel_tol=0, abs_tol=1e-15)
    training_status = read(folder / "train/training_status.json")
    assert training_status["status"] == "complete" and training_status["step"] == training_status["steps"] == steps
    assert training_status["task_sampling"] == state == status["training"]["task_sampling"]

    frozen = read(folder / "immutable_manifest.json")["source_sha256"]
    validations = {row["task"]: row for row in comparison["validation"]}
    summary_pairs = {row["task"]: row["paired"] for row in entry["task_pairs"]}
    assert len(comparison["validation"]) == len(entry["task_pairs"]) == 10
    assert set(validations) == set(summary_pairs) == set(comparison["tasks"]) == tasks
    for task in tasks:
        sub = folder / "eval" / task
        episodes, summary = read(sub / "episodes.json"), read(sub / "summary.json")
        metadata, receipt = read(sub / "evaluation_manifest.json"), read(sub / "validation.json")
        assert [row["seed"] for row in episodes] == seeds
        assert all(row["task"] == task and row["chunk_size"] == row["n_action_steps"] == 50 for row in episodes)
        assert summary["task"] == metadata["task"] == receipt["task"] == task
        assert summary["episodes"] == receipt["episodes"] == 25
        assert summary["successes"] == receipt["successes"] == sum(row["success"] for row in episodes)
        assert summary["chunk_size"] == summary["n_action_steps"] == metadata["chunk_size"] == metadata["n_action_steps"] == 50
        assert summary["seeds"] == [seeds[0], seeds[-1]] and metadata["seeds"] == seeds
        assert metadata["fps"] == 15 and metadata["source_sha256"] == frozen
        assert summary["policy_path"] == metadata["policy_path"] == checkpoint["policy_path"]
        assert summary["horizon_steps"] == metadata["horizon_steps"] == read(RESULTS / "baseline" / task / "summary.json")["horizon_steps"]
        assert receipt == validations[task] and receipt["status"] == "PASS" and receipt["checkpoint"] == checkpoint
        assert [row["seed"] for row in receipt["episode_checks"]] == seeds
        for filename in ("summary", "episodes", "evaluation_manifest"):
            assert sha256(sub / (filename + ".json")) == receipt[filename + "_sha256"], (task, filename)
        for key in ("model_sha256", "config_sha256", "processor_sha256", "checkpoint_manifest_sha256"):
            assert metadata[key] == checkpoint[key], (task, key)
        assert summary_pairs[task] == comparison["tasks"][task]["paired"]
    for key, value in {"episodes": 250, "successes": successes, "training_steps": steps,
                       "training_episodes": 500, "training_frames": 226547, "batch_size": 16,
                       "training_seed": 1000, "chunk_size": 50, "n_action_steps": 50,
                       "action_representation": identity["action_representation"], "model_sha256": identity["model_sha256"]}.items():
        assert entry[key] == value, (folder.name, "summary", key)
    assert entry["paired"] == comparison["combined"]
    assert ROOT / entry["paired_evidence"] == folder / "analysis/comparison.json"
    assert entry["comparison_sha256"] == sha256(folder / "analysis/comparison.json")
    archive_counts = verify_drawer_archive(folder, frozen)
    return dict(folder=folder, outcomes=right, comparison=comparison, identity=identity, identity_path=identity_path,
                dataset=dataset, validation=validation, train=train, frozen=frozen,
                metrics={row["step"]: row for row in metrics_list}, archive_counts=archive_counts)

def verify_drawer_comparisons(base, entries):
    old_folder = RESULTS / "strategy_replacement"
    old = outcomes(old_folder / "eval")
    long = verify_drawer_training(RESULTS / "drawer_clearance_balanced", 100000, 213,
                                  entries["drawer_clearance_balanced"])
    short = verify_drawer_training(RESULTS / "drawer_clearance_budget25k", 25000, 138,
                                   entries["drawer_clearance_budget25k"])
    for current, reference, reference_folder in ((long, old, old_folder), (short, long["outcomes"], long["folder"])):
        report = current["comparison"]
        check_paired(reference, current["outcomes"], report["combined"], current["folder"].name)
        assert report["reference"]["comparison_sha256"] == sha256(reference_folder / "analysis/comparison.json")
        assert report["reference"]["dataset_manifest_sha256"] == sha256(reference_folder / "dataset_manifest.json")
        for task in report["tasks"]:
            left = {k: v for k, v in reference.items() if k[0] == task}
            right = {k: v for k, v in current["outcomes"].items() if k[0] == task}
            check_paired(left, right, report["tasks"][task]["paired"], (current["folder"].name, task))
    assert (long["comparison"]["combined"]["failure_to_success"], long["comparison"]["combined"]["success_to_failure"]) == (79, 13)
    assert set(long["comparison"]["groups"]) == {"replaced2", "retained8"}
    for group, tasks in (("replaced2", {"T4", "T7"}), ("retained8", {f"T{i}" for i in range(1, 11)} - {"T4", "T7"})):
        left = {k: v for k, v in old.items() if k[0] in tasks}
        right = {k: v for k, v in long["outcomes"].items() if k[0] in tasks}
        check_paired(left, right, long["comparison"]["groups"][group], group)
        assert entries["drawer_clearance_balanced"]["groups"][group] == long["comparison"]["groups"][group]
    check_paired({k: base[k] for k in long["outcomes"]}, long["outcomes"], long["comparison"]["historical_baseline"]["paired"], "historical baseline")
    check_paired(old, short["outcomes"], short["comparison"]["secondary_v3"]["paired"], "25k historical v3")
    for task in long["comparison"]["tasks"]:
        l = {k: v for k, v in long["outcomes"].items() if k[0] == task}
        s = {k: v for k, v in short["outcomes"].items() if k[0] == task}
        check_paired({k: base[k] for k in l}, l, long["comparison"]["tasks"][task]["historical_baseline_paired"], (task, "historical baseline"))
        check_paired({k: old[k] for k in s}, s, short["comparison"]["tasks"][task]["v3_paired"], (task, "v3"))
    reverse = paired(short["outcomes"], long["outcomes"])
    assert (reverse["control_successes"], reverse["candidate_successes"], reverse["failure_to_success"], reverse["success_to_failure"]) == (138, 213, 83, 8)
    differences = {task: sum(v for (t, _), v in long["outcomes"].items() if t == task) -
                   sum(v for (t, _), v in short["outcomes"].items() if t == task) for task in long["comparison"]["tasks"]}
    assert {task for task, delta in differences.items() if delta == 0} == {"T6"}
    assert sum(delta > 0 for delta in differences.values()) == 9

    # Dataset byte identities and provenance agree; samples/weights are not shipped.
    for key in ("files", "provenance", "task_index_to_task", "task_frame_counts", "task_episode_indices", "task_frame_ranges", "stats_method"):
        assert short["dataset"][key] == long["dataset"][key], ("same dataset", key)
    assert sha256(short["folder"] / "reference_dataset_manifest.json") == sha256(long["folder"] / "dataset_manifest.json")
    assert short["dataset"]["reference_dataset_manifest_sha256"] == sha256(long["folder"] / "dataset_manifest.json")
    assert short["dataset"]["same_content"] is short["dataset"]["no_recollection"] is True
    for key in ("all_file_content_sha256_equal", "provenance_equal", "all_dataset_files_hardlinked"):
        assert short["validation"][key] is True, key
    assert short["validation"]["normalization_recomputed"] is False and short["validation"]["new_demonstrations"] == 0
    assert short["validation"]["identical_file_count"] == len(long["dataset"]["files"])
    for key in ("numeric_arrays_exact_to_sources", "episode_indices_and_task_mapping_match", "video_references_and_durations_valid", "retained_400_exact_provenance"):
        assert long["validation"][key] is True, key
    for key in ("initial_policy_sha256", "initial_policy_revision", "stats_sha256", "processor_sha256"):
        assert short["identity"][key] == long["identity"][key], key
    allowed = {"steps", "policy.scheduler_decay_steps", "scheduler.num_decay_steps", "output_dir", "dataset.root"}
    assert config_differences(long["train"], short["train"]) == allowed
    audit = short["identity"]["training_config_audit"]["full_config_comparison"]
    assert audit["status"] == "PASS" and {row["path"] for row in audit["differences"]} == allowed
    assert audit["reference_train_config_sha256"] == long["identity"]["training_config_sha256"]
    sampler_long, sampler_short = long["identity"]["sampler_state"]["sampler"], short["identity"]["sampler_state"]["sampler"]
    assert config_differences(sampler_long, sampler_short) == {"total_samples"}
    for path, digest in long["frozen"].items():
        if path.endswith(("/eval_smolvla_instrumented.py", "/sim_env.py", "/eval_diagnostics.py", "/rby1_format.py", "/task_balanced_sampler.py")):
            assert short["frozen"][path] == digest, ("shared evaluator/sampler", path)

    prefix = read(short["folder"] / "sampling_prefix_check.json")
    assert prefix["status"] == "PASS" and prefix["reference_steps"] == 100000 and prefix["compared_samples"] == 400000
    assert prefix == short["identity"]["sample_prefix_check"] == short["comparison"]["checkpoint"]["sample_prefix_check"]
    assert sha256(short["folder"] / "sampling_prefix_check.json") == short["identity"]["sampling_prefix_check_sha256"]
    assert prefix["reference_metrics_sha256"] == sha256(long["folder"] / "train/metrics.jsonl")
    assert prefix["reference_model_manifest_sha256"] == sha256(long["identity_path"])
    assert prefix["reference_dataset_manifest_sha256"] == sha256(long["folder"] / "dataset_manifest.json")
    assert prefix["candidate_dataset_manifest_sha256"] == sha256(short["folder"] / "dataset_manifest.json")
    assert prefix["eligible_pool_sha256"] == sampler_long["eligible_pool_sha256"] == sampler_short["eligible_pool_sha256"]
    assert prefix["current_prefix_sha256"] == prefix["parent_prefix_sha256"]
    assert prefix["first400k_chain_sha256"] == prefix["reference_first400k_chain_sha256"] == short["identity"]["sampler_state"]["actual_index_chain_sha256"]
    assert prefix["task_sample_counts"] == [40000] * 10
    assert prefix["checked_reference_metric_steps"] == list(short["metrics"])
    for step, row in short["metrics"].items():
        reference = long["metrics"][step]
        for key in ("actual_index_chain_sha256", "consumed_samples", "task_sample_counts"):
            assert row[key] == reference[key], ("sample prefix", step, key)
    assert long["metrics"][25000]["actual_index_chain_sha256"] == prefix["first400k_chain_sha256"]
    result = {}
    for current in (long, short):
        result[current["folder"].name] = {**totals(current["outcomes"]), **current["archive_counts"],
            "paired": current["comparison"]["combined"], "training_frames": 226547,
            "sampled_anchors": current["identity"]["sampler_state"]["consumed_samples"],
            "excluded_model_weights_checked": False, "excluded_dataset_samples_checked": False}
    result["same_data_budget_comparison"] = {**reverse, "tasks_better": 9, "tasks_tied": ["T6"],
        "matching_prefix_metric_anchors": len(short["metrics"]), "sample_prefix": 400000,
        "steps_and_decay_schedule_changed_together": True, "training_seeds": 1,
        "training_loss_is_validation_loss": False, "excluded_sample_stream_reconstructed": False}
    return result

class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ("href", "src") and v)

def local_links(file):
    content = file.read_text()
    if file.suffix == ".html":
        parser = LinkParser(); parser.feed(content); return parser.links
    # Repository Markdown uses ordinary inline links; code examples are removed.
    content = re.sub(r"```.*?```", "", content, flags=re.S)
    return [m.group(1) for m in re.finditer(r"\]\(([^)]+)\)", content)]

def main():
    base = outcomes(RESULTS / "baseline")
    assert totals(base) == {"episodes": 500, "successes": 274}
    aggregate = read(RESULTS / "baseline/results.json")
    for row in aggregate["tasks"]:
        selected = {k: v for k, v in base.items() if k[0] == row["task"]}
        assert totals(selected) == {"episodes": row["episodes"], "successes": row["successes"]}
        assert set(k[1] for k in selected) == set(range(100000, 100050))
    report = {"baseline": totals(base)}
    action = outcomes(RESULTS / "action10")
    assert totals(action) == {"episodes": 250, "successes": 125}
    report["action10"] = paired({k: base[k] for k in action}, action)
    assert report["action10"]["control_successes"] == 126
    assert report["action10"]["failure_to_success"] == 43
    assert report["action10"]["success_to_failure"] == 44
    mix = outcomes(RESULTS / "recovery_mix")
    assert totals(mix) == {"episodes": 250, "successes": 101}
    assert all(200000 <= k[1] <= 200024 for k in mix)
    report["recovery_mix"] = totals(mix)
    incomplete = outcomes(RESULTS / "recovery_finetune_incomplete")
    assert totals(incomplete) == {"episodes": 103, "successes": 7}
    report["recovery_finetune"] = {**totals(incomplete), "status": "cancelled; incomplete; not a final success rate"}
    for name in ("slew", "observer", "gt_pose"):
        folder = RESULTS / name
        if name == "slew":
            right = outcomes(folder); left = {k: base[k] for k in right}
        else:
            left = outcomes(folder / "control/eval")
            right = outcomes(folder / "candidate/eval")
        assert len(right) == 75
        assert set(k[0] for k in right) == {"T1", "T3", "T7"}
        assert all(100000 <= k[1] <= 100024 for k in right)
        measured = paired(left, right)
        saved = read(folder / "analysis/comparison.json")["combined"]["paired"]
        for key, value in measured.items():
            other = saved.get(key, saved.get("baseline_successes") if key == "control_successes" else None)
            assert other is not None and math.isclose(value, other, abs_tol=1e-12), (name, key, value, other)
        report[name] = measured
    # Joint-delta publication: derive both comparisons from archived outcomes.
    delta_rows = []
    summary_entries = {r["id"]: r for r in read(RESULTS / "experiment_summary.json")["experiments"]}
    identity = read(ROOT / "artifacts/configs/joint_delta/joint_delta_manifest.json")
    assert identity["completed_steps"] == 25000 and identity["training_mode"] == "official"
    assert identity["dataset_episodes"] == 500 and identity["dataset_frames"] == 188315
    for name, steps in (("joint_delta", 50), ("joint_delta_action15", 15)):
        folder = RESULTS / name
        right = outcomes(folder / "eval")
        assert len(right) == 250 and set(k[0] for k in right) == {f"T{i}" for i in range(1, 11)}
        assert all(100000 <= k[1] <= 100024 for k in right)
        left = {k: base[k] for k in right} if steps == 50 else delta_rows[0]
        measured = paired(left, right)
        comparison = read(folder / "analysis/comparison.json")
        assert comparison["status"] == "complete"
        saved = comparison["combined"]
        for key, value in measured.items():
            other = saved.get("baseline_successes") if key == "control_successes" else saved[key]
            assert math.isclose(value, other, abs_tol=1e-12), (name, key)
        entry = summary_entries[name]
        assert entry["episodes"] == 250 and entry["successes"] == sum(right.values())
        assert entry["model_sha256"] == identity["model_sha256"] and entry["n_action_steps"] == steps
        for task in {k[0] for k in right}:
            sub = folder / "eval" / task
            task_rows = read(sub / "episodes.json")
            task_summary = read(sub / "summary.json")
            metadata = read(sub / "run_metadata.json")
            assert [r["seed"] for r in task_rows] == list(range(100000, 100025))
            assert task_summary["complete"] and task_summary["episodes"] == 25
            assert task_summary["successes"] == sum(r["success"] for r in task_rows)
            assert task_summary["n_action_steps"] == metadata["n_action_steps"] == steps
            assert task_summary["chunk_size"] == metadata["chunk_size"] == 50
            assert task_summary["joint_delta_metadata"] == metadata
            assert metadata["model_sha256"] == identity["model_sha256"]
            assert metadata["stats_sha256"] == identity["stats_sha256"]
            assert metadata["processor_sha256"] == identity["processor_sha256"]
            assert metadata["policy_config_sha256"] == identity["config_sha256"]
            assert metadata["training_config_sha256"] == identity["training_config_sha256"]
            assert all(r["n_action_steps"] == steps and r["chunk_size"] == 50 for r in task_rows)
        if steps == 15:
            context = paired({k: base[k] for k in right}, right)
            for key, value in context.items():
                field = "baseline_successes" if key == "control_successes" else key
                assert math.isclose(value, comparison["absolute_baseline_context"][field], abs_tol=1e-12)
        delta_rows.append(right); report[name] = measured
    for name, field in (("config.json", "config_sha256"), ("train_config.json", "training_config_sha256"),
                        ("joint_delta_stats.json", "stats_sha256")):
        assert hashlib.sha256((ROOT / "artifacts/configs/joint_delta" / name).read_bytes()).hexdigest() == identity[field]
    report["strategy_replacement"] = verify_strategy_replacement(base, summary_entries["strategy_replacement"])
    report.update(verify_drawer_comparisons(base, summary_entries))
    from verify_expanded1000 import verify_expanded1000
    report["expanded1000_balanced150k"] = verify_expanded1000(base, summary_entries["expanded1000_balanced150k"])
    # Every evidence file copied to the publication is checked against its manifest.
    copies = read(ROOT / "artifacts/provenance/copied_files.json")["files"]
    for row in copies:
        path = ROOT / row["published"]
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], path
    python_count = 0
    for file in ROOT.rglob("*.py"):
        if ".git" in file.parts: continue
        ast.parse(file.read_text(), filename=str(file)); python_count += 1
    link_count = 0
    for file in list(ROOT.rglob("*.md")) + list((ROOT / "reports").rglob("*.html")):
        for link in local_links(file):
            if link.startswith(("#", "data:", "mailto:", "javascript:")) or "${" in link: continue
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc: continue
            target = (file.parent / unquote(parsed.path)).resolve()
            assert target.is_relative_to(ROOT), (file, link, "outside repository")
            assert target.exists(), (file, link, "missing link")
            link_count += 1
    sha_file = ROOT / "artifacts/provenance/files.sha256"
    sha_count = 0
    if sha_file.exists():
        for line in sha_file.read_text().splitlines():
            expected, relative = line.split("  ", 1)
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
            sha_count += 1
    report["checks"] = dict(copied_files=len(copies), python_syntax_files=python_count,
                            local_links=link_count, release_hashes=sha_count,
                            simulator_rerun=False, status="PASS")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
