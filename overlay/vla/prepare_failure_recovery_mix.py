#!/usr/bin/env python3
"""Prepare 25 original successes/task for a new 25+25 failure-recovery mix.

Select sorted successful source episodes [::2], retain all original bytes, and
hard-link immutable PNG/NPZ/state-journal data into the new experiment. Metadata
is copied, never linked, and the destination episode.json gains mix provenance.
All linked/copied content is hashed. No simulator, exporter or trainer is run.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

VLA = Path(__file__).resolve().parent
TASKS = [f"T{i}" for i in range(1, 11)]
RULE = "saved successes sorted by (seed, raw episode ID), take [::2] from exactly50 ->25/task"
IGNORED_FILES = {"episode.json", "export.log", "baseline_provenance.json"}
LINK_SUFFIXES = {".png", ".npz", ".jsonl"}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def choose_source(source, dataset):
    selected = {}
    for task in TASKS:
        raw = source / task / "oracle_raw"
        journal = raw / "oracle_attempts.jsonl"
        rows = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
        require(all(row["task"] == task and type(row["saved"]) is bool for row in rows), f"{task}: invalid journal")
        saved = sorted((row for row in rows if row["saved"]), key=lambda row: (row["seed"], row["raw"]))
        require(len(saved) == 50, f"{task}: source must contain exactly50 successful demonstrations")
        require(len({row["seed"] for row in saved}) == 50 and len({row["raw"] for row in saved}) == 50,
                f"{task}: duplicate successful seeds/raw IDs")
        require(all(0 <= row["seed"] < 10000 for row in saved), f"{task}: evaluation seed found in training source")
        history_path = source / task / "oracle/meta/keyboard_episodes.json"
        history = read_json(history_path)
        by_id = {row["raw_episode_id"]: row for row in history}
        require(len(history) == len(by_id) == 50, f"{task}: source export history mismatch")
        records = []
        for rank, row in enumerate(saved[::2]):
            require(Path(row["raw"]).name == row["raw"] and row["raw"].startswith("episode-"), f"{task}: unsafe raw path")
            episode = raw / row["raw"]
            require(episode.is_dir() and not episode.is_symlink(), f"{task}: missing or linked raw episode")
            metadata = read_json(episode / "episode.json")
            initial = read_json(episode / "initial_state.json")
            require(metadata["task"] == task and metadata["status"] == "saved" and metadata["success"] is True
                    and metadata["success_original"] is True and metadata["success_label_source"] == "success_original"
                    and not metadata.get("is_smoke_test") and not row.get("self_contacts"), f"{task}: source eligibility invalid")
            require(metadata["frames"] == row["frames"] and metadata["fps"] == 15
                    and initial["layout"]["seed"] == row["seed"], f"{task}: source frame/FPS/seed mismatch")
            episode_id = metadata["episode_id"]
            require(row["raw"] == "episode-" + episode_id and episode_id in by_id, f"{task}: source ID mismatch")
            exported = by_id[episode_id]
            require(Path(exported["raw_directory"]).resolve() == episode.resolve()
                    and exported["frames"] == row["frames"] and exported["success_original"] is True,
                    f"{task}: raw/export provenance mismatch")
            records.append({"task": task, "selection_rank": rank, "source_sorted_success_index": rank * 2,
                            "seed": row["seed"], "frames": row["frames"], "episode_id": episode_id,
                            "raw_name": row["raw"], "source_raw": str(episode),
                            "source_export": str(source / task / "oracle"),
                            "source_export_episode_index": exported["episode_index"],
                            "source_episode_sha256": sha(episode / "episode.json"),
                            "source_trajectory_sha256": sha(episode / "trajectory.npz"),
                            "source_initial_state_sha256": sha(episode / "initial_state.json"),
                            "destination_raw": str(dataset / task / "oracle_raw" / row["raw"]),
                            "mix_origin": "baseline"})
        selected[task] = {"selected": records, "selected_episodes": 25,
                          "frames": sum(row["frames"] for row in records),
                          "seeds": [row["seed"] for row in records],
                          "source_journal": str(journal), "source_journal_sha256": sha(journal),
                          "source_export_history_sha256": sha(history_path)}
    return {"schema_version": 1, "selection_rule": RULE, "source_root": str(source),
            "dataset_root": str(dataset), "selected_per_task": 25, "selected_episodes": 250,
            "selected_frames": sum(value["frames"] for value in selected.values()), "tasks": selected,
            "source_modified": False, "evaluation_seed_range_excluded": [100000, 100049],
            "new_recovery_requirement": "25 successful induced failure-to-recovery episodes/task; correction frames only for BC; failed prefix audit-only"}


def content_paths(source):
    paths = []
    for path in sorted(source.rglob("*")):
        require(not path.is_symlink(), f"Source symlink unsupported: {path}")
        if path.is_file() and path.relative_to(source).as_posix() not in IGNORED_FILES:
            paths.append(path)
    return paths


def destination_metadata(record, selection_sha):
    source = Path(record["source_raw"])
    metadata = read_json(source / "episode.json")
    metadata.update(mix_origin="baseline", eligible_for_training=True,
                    mix_provenance={"selection_sha256": selection_sha, "source_raw": str(source),
                                    "source_episode_sha256": record["source_episode_sha256"],
                                    "source_trajectory_sha256": record["source_trajectory_sha256"],
                                    "source_seed": record["seed"], "selection_rank": record["selection_rank"],
                                    "source_export_episode_index": record["source_export_episode_index"]})
    return metadata


def validate_numeric(source, record):
    import numpy as np
    metadata = read_json(source / "episode.json")
    count = record["frames"]
    with np.load(source / "trajectory.npz", allow_pickle=False) as arrays:
        require(all(len(arrays[key]) == count and np.isfinite(arrays[key]).all() for key in arrays.files), f"Invalid numeric arrays: {source}")
        require(arrays["action"].shape == arrays["observation.state"].shape == (count, 18), f"Wrong joint shape: {source}")
        require(bool(arrays["success_original"][-1, 0]), f"Final success is false: {source}")
        time_values = arrays["observation.sim_time"].reshape(-1)
        require(np.allclose(np.diff(time_values), 1 / 15, atol=1e-6), f"Invalid clock interval: {source}")
        require(np.max(np.abs(arrays["observation.camera_time"] - time_values[:, None])) < 1e-5, f"Camera clock mismatch: {source}")
    require(sum(1 for _ in (source / "success_state.jsonl").open()) == count, f"Snapshot length mismatch: {source}")
    for camera in metadata["cameras"]:
        require({path.name for path in (source / camera).glob("*.png")} == {f"{i:06d}.png" for i in range(count)},
                f"Missing/extra image frames: {source}/{camera}")


def verify_episode(record, selection_sha, *, full_hashes=True):
    source, destination = Path(record["source_raw"]), Path(record["destination_raw"])
    require(destination.is_dir() and not destination.is_symlink(), f"Missing destination: {destination}")
    require(read_json(destination / "episode.json") == destination_metadata(record, selection_sha), f"Destination metadata changed: {destination}")
    provenance = read_json(destination / "baseline_provenance.json")
    require(provenance["selection_sha256"] == selection_sha and provenance["source_raw"] == str(source), f"Wrong provenance: {destination}")
    require(sha(source / "episode.json") == record["source_episode_sha256"], f"Original source metadata changed: {source}")
    require(sha(source / "trajectory.npz") == record["source_trajectory_sha256"], f"Original trajectory changed: {source}")
    require(sha(source / "initial_state.json") == record["source_initial_state_sha256"], f"Original initial state changed: {source}")
    expected = provenance["files"]
    require({path.relative_to(source).as_posix() for path in content_paths(source)} == set(expected), f"Source content list changed: {source}")
    allowed_extra = {"episode.json", "baseline_provenance.json", "export.log"}
    require({path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()} - allowed_extra == set(expected),
            f"Destination content list changed: {destination}")
    for relative, entry in expected.items():
        original, copied = source / relative, destination / relative
        require(not copied.is_symlink() and original.stat().st_size == copied.stat().st_size == entry["bytes"], f"Wrong copied file: {copied}")
        same_inode = os.path.samestat(original.stat(), copied.stat())
        if entry["mode"] == "hardlink":
            require(same_inode, f"Linked immutable file replaced: {copied}")
        else:
            require(not same_inode, f"Metadata must be a separate file: {copied}")
        if full_hashes:
            require(sha(original) == entry["sha256"], f"Source content changed: {original}")
            # One content hash suffices when both names point to the same inode.
            if not same_inode:
                require(sha(copied) == entry["sha256"], f"Copied content differs: {copied}")
    validate_numeric(destination, record)
    return {"task": record["task"], "seed": record["seed"], "episode_id": record["episode_id"],
            "frames": record["frames"], "mix_origin": "baseline", "status": "PASS",
            "destination_raw": str(destination), "files": len(expected),
            "logical_bytes": sum(entry["bytes"] for entry in expected.values()),
            "source_episode_sha256": record["source_episode_sha256"],
            "trajectory_sha256": record["source_trajectory_sha256"],
            "provenance_sha256": sha(destination / "baseline_provenance.json")}


def prepare_episode(record, selection_sha):
    source, destination = Path(record["source_raw"]), Path(record["destination_raw"])
    if destination.exists():
        return verify_episode(record, selection_sha)
    validate_numeric(source, record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(".baseline-building-" + record["episode_id"])
    staging.mkdir(exist_ok=True)
    files = {}
    expected = set()
    for original in content_paths(source):
        relative = original.relative_to(source).as_posix()
        expected.add(relative)
        copied = staging / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(original)
        link = original.suffix in LINK_SUFFIXES
        if copied.exists():
            require(not copied.is_symlink() and sha(copied) == digest, f"Interrupted staging file differs: {copied}")
            require(os.path.samestat(original.stat(), copied.stat()) == link, f"Wrong staging copy mode: {copied}")
        elif link:
            os.link(original, copied)
        else:
            shutil.copy2(original, copied)
        files[relative] = {"sha256": digest, "bytes": original.stat().st_size, "mode": "hardlink" if link else "copy"}
    allowed = expected | {"episode.json", "baseline_provenance.json"}
    require({path.relative_to(staging).as_posix() for path in staging.rglob("*") if path.is_file()} <= allowed,
            f"Unexpected file in staging: {staging}")
    write_json(staging / "episode.json", destination_metadata(record, selection_sha))
    write_json(staging / "baseline_provenance.json", {"schema_version": 1, "selection_sha256": selection_sha,
               "source_raw": str(source), "source_episode_sha256": record["source_episode_sha256"],
               "source_seed": record["seed"], "source_export_episode_index": record["source_export_episode_index"],
               "mix_origin": "baseline", "files": files})
    staging.rename(destination)
    # Hashes were just computed from every immutable input; verify the destination
    # identities, metadata, shapes and clocks without reading image bytes twice.
    return verify_episode(record, selection_sha, full_hashes=False)


def run(args):
    source = args.source_root.expanduser().resolve(strict=True)
    dataset = args.dataset_root.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    require(source != dataset and not dataset.is_relative_to(source) and not source.is_relative_to(dataset), "New dataset must be separate from the original source")
    selection = choose_source(source, dataset)
    selection_sha = json_sha(selection)
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_write_files": False, "will_use_gpu": False,
                          "selection_sha256": selection_sha, "selection": selection}, ensure_ascii=False, indent=2))
        return
    if args.verify_only:
        manifest = read_json(run_dir / "baseline_selection.json")
        require(manifest["status"] == "complete" and manifest["selection_sha256"] == selection_sha
                and manifest["selection"] == selection, "Selection manifest mismatch/incomplete")
        checked = [verify_episode(record, selection_sha) for task in TASKS for record in selection["tasks"][task]["selected"]]
        require(len(checked) == 250, "Verification requires250 baseline episodes")
        print(json.dumps({"status": "PASS", "episodes": 250, "frames": selection["selected_frames"], "selection_sha256": selection_sha}))
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".baseline_preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = run_dir / "baseline_selection.json"
        if manifest_path.exists():
            old = read_json(manifest_path)
            require(old["selection_sha256"] == selection_sha and old["selection"] == selection, "Existing selection differs; no overwrite")
        else:
            write_json(manifest_path, {"status": "preparing", "created_at": now(), "selection_sha256": selection_sha,
                                      "selection": selection, "script_sha256": sha(__file__)})
        state = {"status": "running", "pid": os.getpid(), "started_at": now(), "episodes": 0,
                 "frames": 0, "selection_sha256": selection_sha, "dataset_root": str(dataset), "current_task": None}
        def update():
            state["updated_at"] = now()
            write_json(run_dir / "baseline_preparation_status.json", state)
        update()
        checked = []
        try:
            for task in TASKS:
                state["current_task"] = task
                for record in selection["tasks"][task]["selected"]:
                    result = prepare_episode(record, selection_sha)
                    checked.append(result)
                    state.update(episodes=len(checked), frames=state["frames"] + record["frames"], last_seed=record["seed"])
                    update()
                print(f"{task}: prepared25 baseline episodes ({selection['tasks'][task]['frames']} frames)", flush=True)
            require(len(checked) == 250 and state["frames"] == selection["selected_frames"], "Baseline mix count mismatch")
            require(choose_source(source, dataset) == selection, "Source selection changed during copying")
            manifest = read_json(manifest_path)
            manifest.update(status="complete", completed_at=now(), validation={"status": "PASS", "episodes": 250,
                            "frames": selection["selected_frames"], "full_source_file_sha256_recorded": True,
                            "original_metadata_unchanged": True, "results": checked})
            write_json(manifest_path, manifest)
            state.update(status="complete", current_task=None, finished_at=now())
            update()
            print(json.dumps({"status": "complete", "episodes": 250, "frames": state["frames"], "manifest": str(manifest_path)}))
        except BaseException as error:
            state.update(status="failed", error=repr(error), finished_at=now())
            update()
            raise


def self_test():
    """Exercise selection and copy isolation using tiny CPU-only source episodes."""
    import numpy as np
    from PIL import Image
    with tempfile.TemporaryDirectory(prefix="failure-mix-test-", dir="/tmp") as directory:
        root = Path(directory)
        source, destination = root / "source", root / "destination"
        for task in TASKS:
            raw = source / task / "oracle_raw"
            raw.mkdir(parents=True)
            rows, history = [], []
            for i in range(50):
                episode_id = f"{task}-{i:04d}"
                episode = raw / ("episode-" + episode_id)
                episode.mkdir()
                (episode / "front").mkdir()
                metadata = {"task": task, "episode_id": episode_id, "status": "saved", "success": True,
                            "success_original": True, "success_label_source": "success_original", "fps": 15,
                            "frames": 2, "cameras": ["front"]}
                write_json(episode / "episode.json", metadata)
                write_json(episode / "initial_state.json", {"layout": {"seed": i}})
                np.savez_compressed(episode / "trajectory.npz", action=np.zeros((2,18)),
                                    **{"observation.state": np.zeros((2,18)), "success_original": np.array([[0],[1]]),
                                       "observation.sim_time": np.array([[0],[1/15]]), "observation.camera_time": np.array([[0],[1/15]])})
                (episode / "success_state.jsonl").write_text('{}\n{}\n')
                (episode / "export.log").write_text('source log must remain unchanged\n')
                for frame in range(2):
                    Image.fromarray(np.zeros((2,2,3), dtype=np.uint8)).save(episode / "front" / f"{frame:06d}.png")
                rows.append({"task": task, "seed": i, "saved": True, "frames": 2, "raw": episode.name})
                history.append({"episode_index": i, "raw_episode_id": episode_id, "raw_directory": str(episode), "frames": 2, "success_original": True})
            rows.insert(1, {"task": task, "seed": 9000, "saved": False})
            (raw / "oracle_attempts.jsonl").write_text(''.join(json.dumps(row)+'\n' for row in reversed(rows)))
            (source / task / "oracle/meta").mkdir(parents=True)
            write_json(source / task / "oracle/meta/keyboard_episodes.json", history)
        selection = choose_source(source, destination)
        assert all(task["seeds"] == list(range(0,50,2)) for task in selection["tasks"].values())
        assert choose_source(source, destination) == selection
        record = selection["tasks"]["T1"]["selected"][0]
        source_episode = Path(record["source_raw"])
        before = {p.name: sha(p) for p in source_episode.iterdir() if p.is_file()}
        result = prepare_episode(record, json_sha(selection))
        copied = Path(record["destination_raw"])
        assert result["frames"] == 2 and read_json(copied / "episode.json")["mix_origin"] == "baseline"
        assert not os.path.samestat((source_episode/'episode.json').stat(), (copied/'episode.json').stat())
        assert not os.path.samestat((source_episode/'initial_state.json').stat(), (copied/'initial_state.json').stat())
        assert os.path.samestat((source_episode/'trajectory.npz').stat(), (copied/'trajectory.npz').stat())
        assert not (copied/'export.log').exists()
        (copied/'export.log').write_text('destination export log\n')
        assert before == {p.name: sha(p) for p in source_episode.iterdir() if p.is_file()}
        assert prepare_episode(record, json_sha(selection)) == result
        (copied/'initial_state.json').write_text('{"corrupted":true}')
        try:
            verify_episode(record, json_sha(selection))
        except ValueError:
            pass
        else:
            raise AssertionError('Corrupted destination was accepted')
        assert before == {p.name: sha(p) for p in source_episode.iterdir() if p.is_file()}
        bad = source/'T2/oracle_raw/oracle_attempts.jsonl'
        rows=[json.loads(line) for line in bad.read_text().splitlines()]
        next(row for row in rows if row['saved'])['seed']=100000
        bad.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        try:
            choose_source(source,destination)
        except ValueError:
            pass
        else:
            raise AssertionError('Evaluation seed was accepted')
    print('PASS: deterministic spread selection; failed rows excluded; source metadata/log isolation; immutable hardlinks; safe idempotence; corrupted copy and eval seed rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=VLA / "datasets/vla_lab")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.dataset_root is None or args.run_dir is None:
        parser.error("--dataset-root and --run-dir are required")
    if args.plan and args.verify_only:
        parser.error("--plan and --verify-only are mutually exclusive")
    run(args)


if __name__ == "__main__":
    main()
