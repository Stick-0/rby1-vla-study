#!/usr/bin/env python3
"""Fully export/validate one new demo, then retain AV1 and auditable numeric raw.

The original validator runs while all PNGs exist. Its immutable receipt precedes
cleanup; a crash during cleanup can resume without claiming a second validation.
"""
from __future__ import annotations
import argparse
import fcntl
from pathlib import Path
import shutil
import sys

from strategy_replacement_io import (PROJECT, read, write, sha, now, require, owned,
    cancelled, disk_guard, inventory, check_commit, clean_raw_pngs)

def export_one(run, seed_directory):
    seed_directory = owned(seed_directory, run)
    require(seed_directory.parent.name == "episodes", "Unexpected episode layout")
    cancelled(run)
    if (seed_directory / "commit.json").exists():
        return check_commit(seed_directory / "commit.json")
    attempt = read(seed_directory / "attempt.json")
    require(attempt["success_original"] is True and attempt["strategy_report"]["passed"] is True
            and not attempt["self_contacts"], "Do not export a failed/incorrect strategy")
    raw = owned(attempt["raw_directory"], seed_directory)
    dataset = seed_directory / "dataset"
    verified = seed_directory / "export_verified.json"
    validation = seed_directory / "validation.json"
    if not verified.exists():
        disk_guard(run, 4.)
        sys.path.insert(0, str(PROJECT / "scripts"))
        from export_keyboard_episode import export
        from validate_keyboard_dataset import validate
        # Interrupted exports are retained. Reuse only a complete single-episode
        # export whose history binds the exact retained raw episode.
        if dataset.exists():
            if (dataset / "meta/keyboard_export_in_progress.json").exists() or not (dataset / "meta/keyboard_episodes.json").exists():
                archive = seed_directory / "interrupted_exports"; archive.mkdir(exist_ok=True)
                dataset.rename(archive / f"dataset-{len(list(archive.iterdir())):03d}")
            else:
                history = read(dataset / "meta/keyboard_episodes.json")
                require(len(history) == 1 and Path(history[0]["raw_directory"]).resolve() == raw, "Existing export belongs to another demo")
        if not dataset.exists(): export(raw, dataset, fmt="rby1")
        validate(dataset)
        result = read(validation)
        require(result["episodes"] == 1 and result["numeric_arrays_exact_to_raw"] is True
                and result["all_video_frame_counts_match"] is True and result["max_raw_to_video_mse"] < 50,
                "Original validator did not pass")
        metadata = read(raw / "episode.json")
        preview = seed_directory / "preview"; preview.mkdir(exist_ok=True)
        for camera in metadata["cameras"]:
            for frame in sorted({0, metadata["frames"]//2, metadata["frames"]-1}):
                shutil.copy2(raw / camera / f"{frame:06d}.png", preview / f"{camera}_{frame:06d}.png")
        hashes = {str(p.relative_to(seed_directory)):sha(p) for p in dataset.rglob("*") if p.is_file()}
        hashes.update({str(p.relative_to(seed_directory)):sha(p) for p in raw.iterdir() if p.is_file()})
        hashes["validation.json"] = sha(validation)
        hashes["attempt.json"] = sha(seed_directory / "attempt.json")
        write(verified, dict(status="PASS", validated_at=now(), artifact_sha256=hashes,
                             cleanup_policy="retain three PNG frames/camera plus AV1, all numeric and success snapshots"))
    receipt = read(verified)
    require(receipt["status"] == "PASS", "Invalid export receipt")
    for relative, expected in receipt["artifact_sha256"].items():
        require(sha(owned(seed_directory / relative, seed_directory)) == expected, "Validated bytes changed before cleanup")
    cancelled(run)
    clean_raw_pngs(raw, seed_directory)
    write(seed_directory / "png_retention.json", dict(status="complete", policy=receipt["cleanup_policy"],
          raw_camera_pngs_removed=True, validated_before_removal=True, validation_sha256=sha(validation)))
    commit = dict(status="PASS", task=attempt["task"], seed=attempt["seed"], frames=read(validation)["frames"],
                  raw_directory=str(raw), dataset_directory=str(dataset), strategy_report=attempt["strategy_report"],
                  artifact_sha256=inventory(seed_directory), validation_sha256=sha(validation), committed_at=now())
    write(seed_directory / "commit.json", commit)
    return check_commit(seed_directory / "commit.json")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--run", type=Path, required=True)
    p.add_argument("--episode", type=Path, required=True); a=p.parse_args()
    with (a.episode / ".export.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(export_one(a.run.resolve(), a.episode.resolve()), flush=True)

if __name__ == "__main__": main()
