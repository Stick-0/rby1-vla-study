#!/usr/bin/env python3
"""Evaluate recovery-only fine-tuning on the mixed-model evaluation's same seeds.

The simulator, per-task validation, source snapshots, and cleanup follow the
existing evaluator. --plan and --self-test are CPU-only and launch no evaluation.
"""
from evaluate_failure_recovery_policy import *  # reuse audited simulation/cleanup helpers
import evaluate_failure_recovery_policy as previous
from prepare_recovery_finetune import verify_selection
from verify_finetune_normalization import verify_checkpoint_processors
from finetune_recovery_policy import BASELINE as ORIGINAL_POLICY, assert_training_config

DEFAULT_POLICY = ROOT / "vla/runs/smolvla_recovery_only_finetune_20261130/checkpoints/005000/pretrained_model"
DEFAULT_RUN = ROOT / "vla/runs/eval_smolvla_recovery_only_finetune_action50_n25_20261130"
DEFAULT_REFERENCE = ROOT / "vla/runs/eval_smolvla_failure_recovery_action50_n25_20261129"
DEFAULT_TRAINING = ROOT / "vla/runs/finetune_recovery_only_20261130/validation.json"
DEFAULT_SELECTION = ROOT / "vla/runs/finetune_recovery_only_20261130/selection.json"


def validate_training_receipt(training, policy, model_sha, selected_frames):
    require(training.get("status") == "PASS", "Fine-tuning requires a PASS validation receipt")
    require(training.get("additional_steps") == 5000 and training.get("baseline_steps") == 25000,
            "Expected original 25k policy plus exactly 5k additional steps")
    require(policy.parent.name == "005000", "Evaluate only the final additional-step checkpoint 005000")
    require(Path(training.get("policy_path", "")).resolve() == policy,
            "Fine-tuning receipt identifies another model")
    require(Path(training.get("baseline_policy", "")).resolve() == ORIGINAL_POLICY.resolve(),
            "Fine-tuning did not start from the original policy")
    require(training.get("model_sha256") == model_sha, "Fine-tuned model SHA mismatch")
    require(training.get("recovery_episodes") == 250 and training.get("recovery_frames") == selected_frames
            and training.get("baseline_episodes_in_training") == 0, "Training was not recovery-only")
    require(training.get("normalization_preserved") is True and training.get("initial_weights_verified") is True,
            "Original weights/normalization were not validated")
    require(training.get("normalization_check", {}).get("status") == "PASS", "Normalization receipt failed")
    config = training.get("configuration_check", {})
    require(config.get("status") == "PASS" and config.get("steps") == 5000
            and config.get("chunk_size") == config.get("n_action_steps") == 50,
            "Fine-tuning configuration receipt differs")


def validate_reference_protocol(metadata, validation):
    require(validation.get("status") == "PASS" and validation.get("episodes") == 250,
            "Paired reference must be a completed 250-episode evaluation")
    require(metadata.get("tasks") == TASKS and metadata.get("seeds") == validation.get("seeds") == SEEDS,
            "Reference seeds/tasks differ from this paired evaluation")
    require(metadata.get("chunk_size") == metadata.get("n_action_steps") == 50
            and metadata.get("episodes_per_task") == 25, "Reference action/episode protocol differs")
    require(validation.get("model_sha256") == metadata.get("model_sha256")
            and validation.get("resolved_policy") == metadata.get("resolved_policy"),
            "Reference model provenance differs")
    require(validation.get("immutable_sources_verified") is True and
            validation.get("fixed_seed_set_verified") is True and metadata.get("heldout_seed_disjoint") is True,
            "Reference provenance/seed validation is incomplete")
    require(not set(SEEDS).intersection(metadata["training_layout_seeds"])
            and not set(SEEDS).intersection(metadata["curriculum_source_seeds"]),
            "Reference evaluation seeds overlap training/curriculum layouts")


def build_metadata(args):
    policy = args.policy.expanduser().resolve(strict=True)
    run = args.run_dir.expanduser().resolve()
    reference = args.reference.expanduser().resolve(strict=True)
    training_path = args.training_validation.expanduser().resolve(strict=True)
    selection_path = args.selection_json.expanduser().resolve(strict=True)
    require(args.episodes == 25 and args.seed_start == 200000 and args.n_action_steps == 50,
            "Use paired seeds 200000..200024, 25 episodes/task, and action chunk 50")
    require(args.min_free_gib >= 2, "Reserve at least 2 GiB disk space")
    require(run != reference and not policy.is_relative_to(run) and not run.is_relative_to(policy),
            "Evaluation output must be separate from checkpoint and reference")
    for path in (policy, run, reference, training_path.parent, selection_path.parent):
        reject_cancelled(path)
    prior = read_json(reference / "run.json")
    reference_validation = read_json(reference / "validation.json")
    validate_reference_protocol(prior, reference_validation)
    previous.verify_hashes(prior, policy=False, sources=True, baseline=False)
    require(sha(reference / "results.json") == reference_validation["results_sha256"],
            "Paired reference results changed after validation")
    require(reference_validation["receipt_file_sha256"] == prior["receipt_file_sha256"],
            "Reference collection/training provenance receipts differ")
    horizons = read_json(PROJECT / "vla_lab/eval_horizons.json")
    require(prior["horizons"] == {task: horizons[task] for task in TASKS}, "Reference horizons changed")
    reference_hashes = {}
    validated_tasks = {row["task"]: row for row in reference_validation["tasks"]}
    require(set(validated_tasks) == set(TASKS), "Incomplete paired reference task receipts")
    for task in TASKS:
        task_root = reference / task
        rows, summary = read_json(task_root / "episodes.json"), read_json(task_root / "summary.json")
        validated = validated_tasks[task]
        require(validated["status"] == "PASS" and validated["episodes"] == 25,
                f"{task}: reference task validation incomplete")
        require([row["seed"] for row in rows] == SEEDS and len(rows) == 25,
                f"{task}: paired reference seed ordering differs")
        require(summary["task"] == task and summary["horizon_steps"] == horizons[task]
                and summary["chunk_size"] == summary["n_action_steps"] == 50
                and summary["episodes"] == 25, f"{task}: reference simulator protocol differs")
        require(all(row["task"] == task and row["chunk_size"] == row["n_action_steps"] == 50 for row in rows)
                and sum(row["success"] for row in rows) == summary["successes"] == validated["successes"],
                f"{task}: reference counts/configuration differ")
        for name in ("episodes.json", "summary.json"):
            actual = sha(task_root / name)
            require(actual == validated["artifact_sha256"][name], f"{task}: reference artifact changed: {name}")
            reference_hashes[f"{task}/{name}"] = actual
    selection_check = verify_selection(selection_path, full_hash=True)
    require(selection_check["status"] == "PASS", "Recovery episode selection failed")
    selection, training = read_json(selection_path), read_json(training_path)
    files = sorted(path for path in policy.iterdir() if path.is_file())
    policy_hashes = {path.name: sha(path) for path in files}
    validate_training_receipt(training, policy, policy_hashes["model.safetensors"], selection["selected_frames"])
    config = read_json(policy / "config.json")
    require(config.get("type") == "smolvla" and config.get("chunk_size") == config.get("n_action_steps") == 50
            and config.get("output_features", {}).get("action", {}).get("shape") == [16],
            "Checkpoint policy/action configuration differs")
    assert_training_config(read_json(policy / "train_config.json"), selection, policy.parents[2], "cuda")
    normalization = verify_checkpoint_processors(policy, ORIGINAL_POLICY)
    sources = dict(prior["immutable_source_sha256"])
    # Retain the old robot USD layer hashes and all simulator code, then add the
    # new orchestration and the receipt validators. No original source is edited.
    collection = read_json(prior["collection_validation"])
    model_layers = {}
    for result in collection["results"]:
        for episode in result["episodes"]:
            layers = episode.get("policy_arm_prefix_validation", {}).get("model_evidence", {}).get("composed_usd_layer_sha256", {})
            for path, expected in layers.items():
                require(path not in model_layers or model_layers[path] == expected, "Robot provenance conflicts")
                model_layers[path] = expected
    require(model_layers, "No robot asset provenance in original collection receipt")
    for name, expected in model_layers.items():
        path = Path(name).resolve(strict=True)
        require(path.is_relative_to(ROOT) and sources.get(str(path.relative_to(ROOT))) == expected
                and sha(path) == expected, f"Robot model asset mismatch: {path}")
    for path in [Path(__file__).resolve(), ROOT / "vla/prepare_recovery_finetune.py",
                 ROOT / "vla/verify_finetune_normalization.py", ROOT / "vla/finetune_recovery_policy.py"]:
        sources[str(path.relative_to(ROOT))] = sha(path)
    receipts = dict(prior["receipt_file_sha256"])
    for path in [training_path, selection_path, reference / "run.json", reference / "validation.json",
                 reference / "results.json"]:
        receipts[str(path)] = sha(path)
    return {
        "schema_version": 3, "created_at": now(), "experiment": "original25k_plus_recovery_only5k_paired_evaluation",
        "checkpoint_step": 5000, "baseline_training_steps": 25000, "additional_training_steps": 5000,
        "collection_validation": prior["collection_validation"], "training_validation": str(training_path),
        "selection_json": str(selection_path), "receipt_file_sha256": receipts,
        "training_dataset_root": selection["dataset"]["root"],
        "training_data_split": {"baseline": 0, "recovery": 250, "episodes": 250, "tasks": 10},
        "training_layout_seeds": prior["training_layout_seeds"], "curriculum_source_seeds": prior["curriculum_source_seeds"],
        "heldout_seed_disjoint": True, "normalization_preserved": normalization,
        "resolved_policy": str(policy), "policy_path": str(policy), "model_sha256": policy_hashes["model.safetensors"],
        "policy_file_sha256": policy_hashes, "chunk_size": 50, "n_action_steps": 50, "episodes_per_task": 25,
        "tasks": TASKS, "seeds": SEEDS, "seed_start": SEEDS[0], "seed_end": SEEDS[-1],
        "horizons": {task: horizons[task] for task in TASKS}, "physical_output": str(run),
        "baseline_root": str(reference), "baseline": str(reference), "baseline_file_sha256": reference_hashes,
        "baseline_relation": "paired_same_seeds_same_horizons_against_mixed_model",
        "paired_reference": True, "paired_reference_root": str(reference),
        "paired_reference_model_sha256": prior["model_sha256"],
        "historical_original_reference": prior["baseline_root"], "historical_reference_paired": False,
        "immutable_source_sha256": sources, "diagnostic_schema": "success-snapshot-v1",
        "gpu_limit_mib": GPU_LIMIT_MIB, "video": "first success and first failure per task",
        "comparison": "paired to prior mixed-model evaluation on seeds200000..200024; original-model historical evaluation uses different seeds",
        "min_free_gib": args.min_free_gib,
        "diagnostics": "cached success snapshot each existing tick; terminal refresh only; no extra physics ticks",
        "scope": "evaluation_and_strict_validation_only; no training or HTML stage",
    }


def self_test():
    import copy
    policy = DEFAULT_POLICY.resolve()
    good = {"status": "PASS", "additional_steps": 5000, "baseline_steps": 25000,
            "policy_path": str(policy), "baseline_policy": str(ORIGINAL_POLICY), "model_sha256": "model",
            "recovery_episodes": 250, "recovery_frames": 98173, "baseline_episodes_in_training": 0,
            "normalization_preserved": True, "initial_weights_verified": True,
            "normalization_check": {"status": "PASS"},
            "configuration_check": {"status": "PASS", "steps": 5000, "chunk_size": 50, "n_action_steps": 50}}
    validate_training_receipt(good, policy, "model", 98173)
    checks = 1
    for key, value in [("status", "FAIL"), ("additional_steps", 25000), ("baseline_steps", 0),
                       ("recovery_episodes", 500), ("recovery_frames", 98172), ("baseline_episodes_in_training", 250),
                       ("model_sha256", "wrong"), ("normalization_preserved", False), ("initial_weights_verified", False)]:
        changed = copy.deepcopy(good)
        changed[key] = value
        try:
            validate_training_receipt(changed, policy, "model", 98173)
        except ValueError:
            checks += 1
        else:
            raise AssertionError(f"Invalid training receipt accepted: {key}")
    source = Path(__file__).read_text()
    require('"checkpoint_step": metadata["checkpoint_step"]' in source,
            "Final validation must use the actual 005000 checkpoint step")
    require('"paired_reference": metadata["paired_reference"]' in source, "Final paired reference metadata missing")
    return {"status": "PASS", "checks": checks + 2, "uses_gpu": False,
            "coverage": "Recovery-only checkpoint/receipt rejection and final checkpoint/paired metadata"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--training-validation", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--selection-json", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--min-free-gib", type=float, default=2.0)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    metadata = build_metadata(args)
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_write_files": False, "will_use_gpu": False,
                          "metadata": metadata, "free_disk_gib": disk_guard(args.run_dir, args.min_free_gib),
                          "commands": {task: task_command(args.run_dir.resolve(), Path(metadata["resolved_policy"]), task, 50)
                                       for task in TASKS}}, indent=2))
        return
    run_evaluation(args, metadata)


# The run_evaluation implementation below is copied from the established runner.
# Only final checkpoint-step and reference-comparison metadata differ; all process
# cleanup, source checks, task validation and resource guards remain unchanged.

def run_evaluation(args, proposed):
    run = Path(proposed["physical_output"])
    disk_guard(run, proposed["min_free_gib"])
    lock_path = ROOT / "vla/runs/.smolvla_evaluation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = find_running_evaluators()
        require(not active, f"Another evaluation process is alive: {active}")
        if (run / "run.json").exists():
            metadata = read_json(run / "run.json")
            for key, value in proposed.items():
                if key != "created_at":
                    require(metadata.get(key) == value, f"Resume metadata changed: {key}")
            verify_snapshot(run)
        else:
            require(not run.exists() or not any(run.iterdir()), f"Nonempty output without run.json: {run}")
            run.mkdir(parents=True, exist_ok=True)
            freeze_sources(run, proposed)
            atomic_json(run / "run.json", proposed)
            metadata = proposed
        previous = read_json(run / "status.json") if (run / "status.json").exists() else {}
        state = {"status": "running", "pid": os.getpid(), "started_at": previous.get("started_at", now()),
                 "resumed_at": now() if previous else None, "updated_at": now(),
                 "output_directory": str(run), "target_episodes": 250, "evaluated": 0, "successes": 0,
                 "n_action_steps": metadata["n_action_steps"], "chunk_size": 50, "episodes_per_task": 25,
                 "seed_start": SEEDS[0], "seed_end": SEEDS[-1], "heldout_seed_disjoint": True,
                 "current_task": None, "task_pid": None, "gpu_limit_mib": GPU_LIMIT_MIB,
                 "tasks": {task: {"status": "queued", "evaluated": 0, "successes": 0} for task in TASKS}}
        peak = int(previous.get("gpu_peak_mib", 0))
        child = None
        known = {}
        spawning = False
        pending_signal = None

        def save():
            state["updated_at"] = now()
            state["evaluated"] = sum(item["evaluated"] for item in state["tasks"].values())
            state["successes"] = sum(item["successes"] for item in state["tasks"].values())
            state["gpu_peak_mib"] = peak
            atomic_json(run / "status.json", state)

        def interrupted(signum, _frame):
            nonlocal pending_signal
            if spawning:
                pending_signal = signum
                return
            raise KeyboardInterrupt(f"signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        save()
        validations = []
        try:
            # Audit all pre-existing outputs before starting any new GPU work.
            for task in TASKS:
                if (run / task).exists():
                    require((run / task / "summary.json").exists(),
                            f"Partial task output preserved: {run / task}. Investigate before any restart; no automatic overwrite.")
                    checked = validate_task(run, task, metadata)
                    if (run / task / "validation.json").exists():
                        old = read_json(run / task / "validation.json")
                        require(old == checked, f"Verified output changed: {task}")
                    atomic_json(run / task / "validation.json", checked)
                    validations.append(checked)
                    state["tasks"][task].update(status="complete", evaluated=25, successes=checked["successes"], resumed=True)
            save()
            verify_hashes(metadata, baseline=True)
            require(peak <= GPU_LIMIT_MIB, "Previous GPU usage exceeded 16 GiB.")
            with (run / "vram.csv").open("a", newline="") as memory_file, (run / "eval.log").open("a", buffering=1) as log:
                memory_writer = csv.writer(memory_file)
                if memory_file.tell() == 0:
                    memory_writer.writerow(["time", "total_mib", "processes", "task", "task_pid", "returncode"])
                for task in TASKS:
                    if state["tasks"][task]["status"] == "complete":
                        continue
                    verify_hashes(metadata)
                    verify_snapshot(run)
                    reject_cancelled(run)
                    state["free_disk_gib"] = disk_guard(run, metadata["min_free_gib"])
                    total, gpu = gpu_sample()
                    peak = max(peak, total)
                    require(total <= GPU_LIMIT_MIB, f"Pre-evaluation GPU usage is {total} MiB (>16 GiB).")
                    directory = run / task
                    directory.mkdir()
                    cmd = task_command(run, Path(metadata["resolved_policy"]), task, metadata["n_action_steps"])
                    atomic_json(directory / "command.json", cmd)
                    state["current_task"] = task
                    state["tasks"][task]["status"] = "running"
                    save()
                    log.write(f"{now()} START {task}\n")
                    with (directory / "evaluation.log").open("ab", buffering=0) as task_log:
                        known = {}
                        spawning = True
                        try:
                            child = subprocess.Popen(cmd, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                                     stdout=task_log, stderr=subprocess.STDOUT,
                                                     start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
                            known.update(group_members(child.pid))
                            require(known or child.poll() is not None, "Cannot identify newly launched evaluation child")
                            state["task_pid"] = child.pid
                            state["owned_processes"] = list(known.values())
                            save()
                        finally:
                            spawning = False
                        if pending_signal is not None:
                            raise KeyboardInterrupt(f"signal {pending_signal} during child startup")
                        last_count = 0
                        save()
                        while True:
                            known.update(group_members(child.pid))
                            reject_cancelled(run)
                            state["free_disk_gib"] = disk_guard(run, metadata["min_free_gib"])
                            total, gpu = gpu_sample()
                            peak = max(peak, total)
                            code = child.poll()
                            memory_writer.writerow([now(), total, json.dumps(gpu), task, child.pid, code])
                            memory_file.flush()
                            require(total <= GPU_LIMIT_MIB, f"GPU usage {total} MiB exceeded 16 GiB; stopping evaluation.")
                            episodes = directory / "episodes.json"
                            if episodes.exists():
                                rows = read_json(episodes)
                                require([row["seed"] for row in rows] == SEEDS[:len(rows)] and len(rows) <= 25,
                                        f"Unexpected live episode seeds: {task}")
                                for row in rows[last_count:]:
                                    log.write(f"{now()} [{task}] {row['seed']} {'SUCCESS' if row['success'] else 'fail'} "
                                              f"({row['steps']} steps, {row['wall_seconds']} s)\n")
                                last_count = len(rows)
                                state["tasks"][task].update(evaluated=len(rows), successes=sum(row["success"] for row in rows),
                                                            last_seed=rows[-1]["seed"] if rows else None)
                            state["gpu_processes"] = gpu
                            state["owned_processes"] = list(known.values())
                            state["child_alive"] = code is None
                            save()
                            if code is not None:
                                break
                            time.sleep(10)
                        stop_child(child, known)
                        child = None
                        known = {}
                    require(code == 0, f"{task} exited {code}; see {directory / 'evaluation.log'}")
                    verify_hashes(metadata)
                    checked = validate_task(run, task, metadata)
                    validations.append(checked)
                    atomic_json(directory / "validation.json", checked)
                    state["tasks"][task].update(status="complete", evaluated=25, successes=checked["successes"])
                    state["task_pid"] = None
                    save()
                    log.write(f"{now()} COMPLETE {task}: {checked['successes']}/25\n")
                state.update(status="validating", current_task=None, task_pid=None)
                save()
                subprocess.run(command(run / "source/eval_summary.py", "--output", run), cwd=PROJECT,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
                verify_hashes(metadata, baseline=True)
                verify_snapshot(run)
                results = read_json(run / "results.json")
                require([row["task"] for row in results["tasks"]] == TASKS, "Incomplete final task results.")
                require(sum(row["episodes"] for row in results["tasks"]) == 250, "Incomplete final episode count.")
                require(math.isclose(results["macro_average"], state["successes"] / 250, abs_tol=1e-12), "Aggregate rate mismatch.")
                validations.sort(key=lambda item: TASKS.index(item["task"]))
                verification = {"status": "PASS", "verified_at": now(), "episodes": 250,
                                "successes": state["successes"], "macro_average": results["macro_average"],
                                "tasks": validations, "gpu_peak_mib": peak, "within_16gib": peak <= GPU_LIMIT_MIB,
                                "model_unchanged": True, "model_sha256": metadata["model_sha256"],
                                "resolved_policy": metadata["resolved_policy"], "checkpoint_step": metadata["checkpoint_step"],
                                "baseline_training_steps": metadata["baseline_training_steps"],
                                "additional_training_steps": metadata["additional_training_steps"],
                                "chunk_size": 50, "n_action_steps": 50, "episodes_per_task": 25,
                                "seeds": SEEDS, "fixed_seed_set_verified": True, "heldout_seed_disjoint": True,
                                "historical_reference_paired": False,
                                "paired_reference": metadata["paired_reference"],
                                "paired_reference_root": metadata["paired_reference_root"],
                                "paired_reference_model_sha256": metadata["paired_reference_model_sha256"],
                                "receipt_file_sha256": metadata["receipt_file_sha256"],
                                "immutable_sources_verified": True, "results_sha256": sha(run / "results.json")}
                atomic_json(run / "validation.json", verification)
                state.update(status="complete", finished_at=now(), evaluation_finished_at=now(),
                             macro_average=results["macro_average"], child_alive=False)
                save()
                (run / "exit_code").write_text("0\n")
                print(json.dumps({"status": "complete", "output": str(run), "successes": state["successes"], "episodes": 250}))
        except BaseException as error:
            stop_child(child, known)
            state.update(status="failed", error=repr(error), finished_at=now(), task_pid=None, child_alive=False)
            save()
            (run / "exit_code").write_text("1\n")
            raise



if __name__ == "__main__":
    main()
