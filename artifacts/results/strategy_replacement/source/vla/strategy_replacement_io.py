"""Small durable receipts shared by the replacement-data collector and queue."""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
RUN = ROOT / "vla/runs/grasp_strategy_replacement_20261203"
REPLACED = ("T3", "T4", "T7", "T10")
TASKS = tuple(f"T{i}" for i in range(1, 11))

def require(value, message):
    if not value: raise ValueError(message)

def now(): return datetime.now().astimezone().isoformat(timespec="seconds")
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally: Path(temporary).unlink(missing_ok=True)

def cancelled(run):
    for parent in (Path(run), *Path(run).parents):
        for name in ("CANCELLED_BY_USER", "CANCEL_PIPELINE", "CANCEL_TRAINING", "CANCEL_COLLECTION"):
            require(not (parent / name).exists(), f"Cancellation marker: {parent / name}")

def owned(path, parent):
    path, parent = Path(path), Path(parent).resolve()
    require(path.resolve().is_relative_to(parent) and path.resolve() != parent, f"Path outside owned output: {path}")
    require(not path.is_symlink(), f"Refuse symlink: {path}")
    return path.resolve()

def disk_guard(path, gib=3.):
    free = shutil.disk_usage(path).free / 1024**3
    require(free >= gib, f"Only {free:.2f} GiB free; need {gib} GiB")
    return free

def inventory(base, exclusions=("commit.json",)):
    result = {}
    for path in sorted(Path(base).rglob("*")):
        require(not path.is_symlink(), f"Unexpected linked collection artifact: {path}")
        if path.is_file() and str(path.relative_to(base)) not in exclusions:
            result[str(path.relative_to(base))] = sha(path)
    return result

def check_commit(path):
    path = Path(path); commit = read(path); base = path.parent
    require(commit["status"] == "PASS" and commit["task"] in REPLACED
            and commit["strategy_report"]["passed"] is True, "Invalid demonstration commit")
    require(base.name == f"seed{commit['seed']:06d}" and base.parent.name == "episodes"
            and base.parents[1].name == commit["task"], "Committed task/seed differs from directory")
    for relative, expected in commit["artifact_sha256"].items():
        p = owned(base / relative, base)
        require(sha(p) == expected, f"Committed artifact changed: {p}")
    require(sha(base / "validation.json") == commit["validation_sha256"], "Validation receipt changed")
    raw = owned(commit["raw_directory"], base); dataset = owned(commit["dataset_directory"], base)
    for p in dataset.rglob("*"):
        if p.is_file(): require(str(p.relative_to(base)) in commit["artifact_sha256"], "Uncommitted dataset file")
    episode = read(raw / "episode.json")
    require(episode["success_original"] is True and episode["status"] == "saved", "Raw success differs")
    return dict(seed=commit["seed"], raw_episode_id=episode["episode_id"], success_original=True,
                strategy_valid=True, dataset_directory=str(dataset), raw_directory=str(raw),
                validation_receipt=dict(path=str(base / "validation.json"), sha256=commit["validation_sha256"]),
                commit_path=str(path.resolve()), commit_sha256=sha(path))

def task_manifest(task_root, task, target):
    require(Path(task_root).name == task and task in REPLACED, "Unexpected collection task directory")
    episodes = [check_commit(p) for p in sorted(Path(task_root).glob("episodes/seed*/commit.json"))]
    phase = Path(task_root).parent.name
    require(phase in ("oracles", "preflight_oracles"), "Unexpected collection phase")
    require(all((9000 <= row["seed"] < 9015) if phase == "preflight_oracles" else (0 <= row["seed"] < 150)
                for row in episodes), "Seed belongs to another collection phase")
    require(len(episodes) <= target and len({r["seed"] for r in episodes}) == len(episodes), "Collection overfilled/duplicate")
    value = dict(status="complete" if len(episodes) == target else "collecting", task=task,
                 target=target, saved=len(episodes), episodes=episodes, updated_at=now())
    write(Path(task_root) / "collection_manifest.json", value)
    return value

def clean_raw_pngs(raw, seed_directory):
    """Only newly generated temporary camera PNGs; retained preview is independent."""
    raw = owned(raw, seed_directory); metadata = read(raw / "episode.json")
    pending = []
    for camera in metadata["cameras"]:
        directory = owned(raw / camera, raw)
        require(directory.name == camera and directory.is_dir(), "Unexpected camera directory")
        for path in directory.iterdir():
            require(not path.is_symlink() and path.is_file() and path.suffix == ".png"
                    and path.stem.isdigit(), f"Refuse non-frame file: {path}")
            pending.append(path)
    for path in pending: path.unlink()
    return len(pending)
