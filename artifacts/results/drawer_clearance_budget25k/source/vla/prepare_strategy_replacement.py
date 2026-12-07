#!/usr/bin/env python3
"""Build an immutable absolute-action v3 view: 300 original + 200 new episodes.

Original six per-task datasets and 200 individually validated replacement
datasets are read only. Videos are hard-linked without transcoding; numeric
tables/indices and merged statistics are written into this experiment only.
No collection, simulator or training is started by this module.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "vla/runs/grasp_strategy_replacement_20261203"
ORIGINAL = ROOT / "vla/datasets/vla_lab"
PROJECT = ROOT / "lightwheel_rby1_transfer"
TASKS = [f"T{i}" for i in range(1, 11)]
REPLACED = {"T3", "T4", "T7", "T10"}
DATASET_REL = "datasets/merged/RBY1-T1-T10-StrategyReplacement"
REPO_ID = "local/RBY1-T1-T10-StrategyReplacement"
MODEL_MANIFEST = "strategy_replacement_manifest.json"
BASELINE = ROOT / "vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
PUBLIC_BASE = Path.home() / ".cache/huggingface/hub/models--lerobot--smolvla_base/snapshots" / BASE_REVISION
PUBLIC_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
RENAME = {f"observation.images.{source}": f"observation.images.camera{i}" for i, source in enumerate(("front", "left", "right"), 1)}


def require(value, message):
    if not value: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream: return hashlib.file_digest(stream, "sha256").hexdigest()


def now(): return datetime.now().astimezone().isoformat()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def cancelled(run):
    for parent in (Path(run), *Path(run).parents):
        for name in ("CANCELLED_BY_USER", "CANCEL_PIPELINE", "CANCEL_TRAINING", "CANCEL_COLLECTION"):
            require(not (parent / name).exists(), f"Cancellation marker: {parent / name}")


def configure_cache(run):
    os.environ["HF_DATASETS_CACHE"] = str(Path(run) / "hf_datasets_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def identity(path):
    path = Path(path); info = path.stat()
    return dict(sha256=sha(path), bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def check_identity(path, expected):
    current = identity(path)
    require(current == expected, f"Immutable source changed: {path}")


def source_dataset(path, task, expected_episodes):
    import numpy as np
    import pandas as pd
    path = Path(path).resolve()
    info = read(path / "meta/info.json")
    history = read(path / "meta/keyboard_episodes.json")
    config = read(path / "meta/keyboard_collection.json")
    require(info["codebase_version"] == "v3.0" and info["robot_type"] == "rby1" and info["fps"] == 15, "Wrong dataset format")
    require(info["total_episodes"] == len(history) == expected_episodes and info["total_tasks"] == 1, "Wrong source episode count")
    require(config["task"] == task and config["export_format"] == "rby1", "Wrong source task/layout")
    require(not (path / "meta/keyboard_export_in_progress.json").exists(), "Source export interrupted")
    require([h["episode_index"] for h in history] == list(range(expected_episodes)), "Source episode ordering changed")
    require(len({h["raw_episode_id"] for h in history}) == expected_episodes, "Repeated source raw ID")
    require(all(h["success_original"] is True and h["success"] is True and not h.get("is_smoke_test", False)
                and h["success_label_source"] == "success_original" for h in history), "Not successful original-predicate demonstrations")
    require(all(0 <= h["initial_layout"]["seed"] < 10000 for h in history), "Training contains evaluation/out-of-range seeds")
    for key in ("action", "observation.state"):
        require(info["features"][key]["shape"] == [16], "Expected absolute16 action/state")
    videos = {k for k, v in info["features"].items() if v["dtype"] == "video"}
    require(videos == {f"observation.images.{name}" for name in ("front", "left", "right")}, "Wrong cameras")
    data = pd.read_parquet(path / "data").sort_values("index").reset_index(drop=True)
    episodes = pd.read_parquet(path / "meta/episodes").sort_values("episode_index").reset_index(drop=True)
    require(len(data) == info["total_frames"] and len(episodes) == expected_episodes, "Source frame count mismatch")
    require(np.array_equal(data["index"], np.arange(len(data))), "Source global indices not contiguous")
    for key in ("action", "observation.state"):
        array = np.stack(data[key]); require(array.shape == (len(data), 16) and np.isfinite(array).all(), "Invalid source numeric arrays")
    require(set(np.unique(np.stack(data["action"])[:, 14:])).issubset({0., 1.}), "Gripper commands not binary")
    return dict(root=path, task=task, info=info, history=history, data=data, episodes=episodes)


def verify_commit(entry, task, run):
    """Verify post-cleanup retained bytes and the pre-cleanup full-RGB receipt."""
    import numpy as np
    commit_path = Path(entry["commit_path"]).resolve()
    require(commit_path.is_relative_to(run / "oracles" / task / "episodes") and commit_path.name == "commit.json", "Unexpected collection commit")
    require(sha(commit_path) == entry["commit_sha256"], "Collection commit changed")
    commit = read(commit_path); base = commit_path.parent
    require(commit["status"] == "PASS" and commit["task"] == task and commit["seed"] == entry["seed"], "Wrong committed demonstration")
    require(commit["strategy_report"]["passed"] is True and entry["strategy_valid"] is True
            and entry["success_original"] is True, "New strategy/original success not validated")
    dataset, raw = Path(entry["dataset_directory"]).resolve(), Path(entry["raw_directory"]).resolve()
    require(dataset == Path(commit["dataset_directory"]).resolve() and raw == Path(commit["raw_directory"]).resolve()
            and dataset.is_relative_to(base) and raw.is_relative_to(base), "Collection paths leave committed episode")
    for relative, expected in commit["artifact_sha256"].items():
        path = Path(relative)
        require(not path.is_absolute() and ".." not in path.parts and not (base / path).is_symlink(), "Unsafe collection artifact")
        require(sha(base / path) == expected, f"Retained collection artifact changed: {path}")
    require(all(str(p.relative_to(base)) in commit["artifact_sha256"] for p in dataset.rglob("*") if p.is_file()),
            "Committed dataset artifact inventory incomplete")
    validation_path = Path(entry["validation_receipt"]["path"]).resolve()
    require(validation_path == base / "validation.json"
            and sha(validation_path) == entry["validation_receipt"]["sha256"] == commit["validation_sha256"], "Validation receipt changed")
    validation = read(validation_path)
    require(validation["episodes"] == 1 and validation["frames"] == commit["frames"] and validation["fps"] == 15
            and validation["format"] == "rby1" and validation["numeric_arrays_exact_to_raw"] is True
            and validation["all_video_frame_counts_match"] is True and validation["max_raw_to_video_mse"] < 50,
            "Original export validation did not pass")
    source = source_dataset(dataset, task, 1)
    history = source["history"][0]
    require(history["raw_episode_id"] == entry["raw_episode_id"] and Path(history["raw_directory"]).resolve() == raw
            and history["initial_layout"]["seed"] == entry["seed"] and history["frames"] == commit["frames"], "New episode provenance differs")
    sys.path.insert(0, str(PROJECT / "scripts"))
    import rby1_format as rby
    metadata = read(raw / "episode.json")
    require(metadata["success_original"] is True and metadata["status"] == "saved", "Retained raw success differs")
    with np.load(raw / "trajectory.npz", allow_pickle=False) as arrays:
        obs, act = rby.resample_indices(len(arrays["observation.state"]), metadata["fps"])
        for key, expected in (("action", rby.action16(arrays["action"], metadata["joint_names"])[act]),
                              ("observation.state", rby.state16(arrays["observation.state"], metadata["joint_names"])[obs])):
            require(np.array_equal(np.stack(source["data"][key]), expected), "Retained raw numeric conversion differs")
    source.update(origin="strategy_replacement", commit_path=str(commit_path), commit_sha256=sha(commit_path))
    return source


def select_sources(run):
    collection_path = run / "collection_manifest.json"; collection = read(collection_path)
    require(collection["status"] == "complete" and set(collection["tasks"]) == REPLACED, "Need all four replacement collections complete")
    result = []
    for task in TASKS:
        if task not in REPLACED:
            source = source_dataset(ORIGINAL / task / "oracle", task, 50)
            source["origin"] = "original"; result.append(source)
        else:
            entries = collection["tasks"][task]["episodes"]
            require(len(entries) == len({r["seed"] for r in entries}) == len({r["raw_episode_id"] for r in entries}) == 50,
                    "Need exactly50 distinct new successes per replacement task")
            require(all(0 <= r["seed"] < 10000 for r in entries), "Evaluation seed leaked into new training")
            for entry in sorted(entries, key=lambda row: row["seed"]):
                cancelled(run); result.append(verify_commit(entry, task, run))
    require(len(result) == 206, "Expected six original datasets and 200 one-episode replacements")
    return result


def assemble_view(sources, output):
    """Pure file composition; all videos remain byte-identical immutable links."""
    import numpy as np
    import pandas as pd
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import load_stats, write_stats, get_hf_features_from_features, to_parquet_with_hf_images
    require(not output.exists(), "Dataset output already exists; preserve interrupted output for inspection")
    output.mkdir(parents=True)
    features = sources[0]["info"]["features"]
    cameras = [k for k, v in features.items() if v["dtype"] == "video"]
    task_names = []
    for source in sources:
        require(source["info"]["features"] == features, "Source dataset feature definitions differ")
        names = pd.read_parquet(source["root"] / "meta/tasks.parquet").index.tolist()
        require(len(names) == 1, "Source contains multiple instructions")
        if names[0] not in task_names: task_names.append(names[0])
        source["instruction"] = names[0]
    data_parts, episode_parts, provenance, links = [], [], [], []
    frame_offset = episode_offset = 0
    camera_files = {key: {} for key in cameras}
    for source in sources:
        data, episodes = source["data"].copy(), source["episodes"].copy()
        data["index"] += frame_offset; data["episode_index"] += episode_offset
        data["task_index"] = task_names.index(source["instruction"])
        episodes["episode_index"] += episode_offset
        episodes["dataset_from_index"] += frame_offset; episodes["dataset_to_index"] += frame_offset
        for key in ("data/chunk_index", "data/file_index", "meta/episodes/chunk_index", "meta/episodes/file_index"):
            episodes[key] = 0
        for i, row in source["episodes"].iterrows():
            history = source["history"][i]
            provenance.append(dict(episode_index=episode_offset + i, task=source["task"], origin=source["origin"],
                source_dataset=str(source["root"]), source_episode_index=i, raw_episode_id=history["raw_episode_id"],
                seed=history["initial_layout"]["seed"], frames=int(row["length"]),
                commit_path=source.get("commit_path"), commit_sha256=source.get("commit_sha256")))
            for key in cameras:
                original = source["root"] / source["info"]["video_path"].format(video_key=key,
                    chunk_index=int(row[f"videos/{key}/chunk_index"]), file_index=int(row[f"videos/{key}/file_index"]))
                require(original.is_file() and not original.is_symlink(), "Missing/linked source video")
                name = str(original)
                if name not in camera_files[key]:
                    file_id = len(camera_files[key]); camera_files[key][name] = file_id
                    destination = output / f"videos/{key}/chunk-{file_id // 1000:03d}/file-{file_id % 1000:03d}.mp4"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    require(original.stat().st_dev == destination.parent.stat().st_dev, "Hardlink view requires the same filesystem; refuse a large silent copy")
                    os.link(original, destination)
                    links.append(dict(source=str(original), destination=str(destination.relative_to(output)), **identity(original)))
                file_id = camera_files[key][name]
                episodes.at[i, f"videos/{key}/chunk_index"] = file_id // 1000
                episodes.at[i, f"videos/{key}/file_index"] = file_id % 1000
        data_parts.append(data); episode_parts.append(episodes)
        frame_offset += len(data); episode_offset += len(episodes)
    data_path = output / "data/chunk-000/file-000.parquet"; data_path.parent.mkdir(parents=True)
    info = deepcopy(sources[0]["info"])
    info.update(total_frames=frame_offset, total_episodes=episode_offset, total_tasks=len(task_names), splits={"train": f"0:{episode_offset}"})
    feature_tuples = deepcopy(features)
    for item in feature_tuples.values(): item["shape"] = tuple(item["shape"])
    to_parquet_with_hf_images(pd.concat(data_parts, ignore_index=True), data_path, get_hf_features_from_features(feature_tuples))
    ep_path = output / "meta/episodes/chunk-000/file-000.parquet"; ep_path.parent.mkdir(parents=True)
    pd.concat(episode_parts, ignore_index=True).to_parquet(ep_path, index=False)
    pd.DataFrame({"task_index": range(len(task_names))}, index=task_names).to_parquet(output / "meta/tasks.parquet")
    write(output / "meta/info.json", info)
    write_stats(aggregate_stats([load_stats(source["root"]) for source in sources]), output)
    write(output / "meta/strategy_replacement_provenance.json", provenance)
    return dict(episodes=episode_offset, frames=frame_offset, tasks=len(task_names), links=links, provenance=provenance)


def check_manifest(run, *, full=True):
    manifest = read(run / "dataset_manifest.json")
    require(manifest["status"] == "PASS" and manifest["schema"] == "strategy-replacement-dataset-v1"
            and manifest["original_episodes"] == 300 and manifest["replacement_episodes"] == 200
            and manifest["episodes"] == 500 and manifest["action_representation"] == "absolute_joint_targets_v1", "Wrong composition receipt")
    dataset = run / DATASET_REL
    require(Path(manifest["dataset_root"]) == dataset, "Wrong composed dataset location")
    require(sha(run / "collection_manifest.json") == manifest["collection_manifest_sha256"], "Collection manifest changed")
    require(sha(run / "dataset_validation.json") == manifest["validation_sha256"], "Composition validation changed")
    actual = {str(p.relative_to(dataset)) for p in dataset.rglob("*") if p.is_file()}
    require(actual == set(manifest["files"]), "Composed dataset inventory changed")
    for relative, expected in manifest["files"].items():
        path = dataset / relative
        require(not path.is_symlink() and path.stat().st_size == expected["bytes"], "Composed dataset file changed")
        if full: check_identity(path, expected)
    if full:
        for name, expected in manifest["source_identity"].items(): check_identity(name, expected)
    for link in manifest["links"]:
        require(os.path.samestat(Path(link["source"]).stat(), (dataset / link["destination"]).stat()), "Immutable video hardlink changed")
    for name, expected in manifest["source_sha256"].items(): require(sha(name) == expected, "Preparation/training source changed")
    return manifest


def prepare(run):
    cancelled(run); configure_cache(run)
    if (run / "dataset_manifest.json").exists(): return check_manifest(run)
    output = run / DATASET_REL; staging = output.with_name(output.name + ".building")
    require(not output.exists() and not staging.exists(), "Existing uncommitted view preserved; inspect it before retry")
    require(shutil.disk_usage(run).free >= 3 * 1024**3, "Less than3GiB safety space before dataset composition")
    sources = select_sources(run)
    # Hash source bytes before linking and verify again after loading the view.
    source_identity = {str(path): identity(path) for source in sources for path in sorted(source["root"].rglob("*")) if path.is_file()}
    for source in sources:
        if source.get("commit_path"):
            commit_path = Path(source["commit_path"]); commit = read(commit_path)
            source_identity[str(commit_path)] = identity(commit_path)
            source_identity[str(commit_path.parent / "validation.json")] = identity(commit_path.parent / "validation.json")
            for relative in commit["artifact_sha256"]:
                path = commit_path.parent / relative; source_identity[str(path)] = identity(path)
    composed = assemble_view(sources, staging)
    require(composed["episodes"] == 500 and composed["tasks"] == 10, "Composed dataset is not500/10")
    counts = {task: [p for p in composed["provenance"] if p["task"] == task] for task in TASKS}
    require(all(len(rows) == 50 and all(row["origin"] == ("strategy_replacement" if task in REPLACED else "original")
                for row in rows) for task, rows in counts.items()), "Wrong task replacement composition")
    from verify_merged_oracles import verify
    validation = verify(staging, [source["root"] for source in sources])
    for name, expected in source_identity.items(): check_identity(name, expected)
    cancelled(run); staging.rename(output)
    validation.update(root=str(output), original_episodes=300, replacement_episodes=200,
                      video_storage="immutable hardlinks; zero re-encoding/copy", source_modified=False)
    write(run / "dataset_validation.json", validation)
    manifest = dict(schema="strategy-replacement-dataset-v1", status="PASS", created_at=now(), dataset_root=str(output),
        episodes=500, frames=composed["frames"], tasks=10, fps=15, original_episodes=300, replacement_episodes=200,
        replaced_tasks=sorted(REPLACED), action_representation="absolute_joint_targets_v1", state_dim=16, action_dim=16,
        collection_manifest_sha256=sha(run / "collection_manifest.json"), validation_sha256=sha(run / "dataset_validation.json"),
        source_identity=source_identity, links=composed["links"], provenance=composed["provenance"],
        files={str(p.relative_to(output)): identity(p) for p in sorted(output.rglob("*")) if p.is_file()},
        source_sha256={str(ROOT / "vla" / name): sha(ROOT / "vla" / name) for name in
                       ("prepare_strategy_replacement.py", "train_strategy_replacement.py", "verify_merged_oracles.py")},
        stats_method="Unmodified LeRobot aggregate_stats over the selected206 source datasets", source_modified=False)
    write(run / "dataset_manifest.json", manifest)
    check_manifest(run)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(); run = args.run.expanduser().resolve()
    require(run.is_dir(), "Collector run directory is missing")
    with (run / "dataset_preparation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = check_manifest(run) if args.check else prepare(run)
    print(json.dumps({k: result[k] for k in ("status", "episodes", "frames", "original_episodes", "replacement_episodes", "dataset_root")}, ensure_ascii=False))


if __name__ == "__main__": main()
