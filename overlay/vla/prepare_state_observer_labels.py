#!/usr/bin/env python3
"""Small RGB-only visual annotation evidence and sparse observer label assembly.

No simulator object state, oracle phase, action command, or evaluation data is
used to decide a label. Visually checked intervals remain weak interval labels:
three or more inspected frames cannot prove every intervening frame.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "vla/datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
RUN = ROOT / "vla/runs/state_observer_20261201"
TARGET_NAMES = ["left_object_held_visual", "placement_completed_visual"]
PILOT_TASKS = {"T1", "T3", "T7"}
PILOT_EPISODES = {0, 10, 20, 30, 40, 45, 49}
CAMERA_RAW = {"front": "first_person", "left": "left_hand", "right": "right_hand"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def training_episode(task, local_episode_index):
    if task not in PILOT_TASKS or local_episode_index not in PILOT_EPISODES:
        raise ValueError("Only predeclared training-scene pilot episodes are allowed")
    source = ROOT / f"vla/datasets/vla_lab/{task}/oracle/meta/keyboard_episodes.json"
    rows = json.loads(source.read_text())
    row = rows[local_episode_index]
    if row["episode_index"] != local_episode_index or row.get("resampled", True):
        raise ValueError("Episode identity/resampling mismatch")
    seed = row["initial_layout"]["seed"]  # Seed identity only; never object layout.
    if not 0 <= seed <= 9999:
        raise ValueError("Evaluation-seed data is prohibited")
    raw = Path(row["raw_directory"]).resolve()
    expected = (ROOT / f"vla/datasets/vla_lab/{task}/oracle_raw").resolve()
    if not raw.is_relative_to(expected):
        raise ValueError("Source is outside original training recordings")
    return {"task": task, "local_episode_index": local_episode_index,
            "merged_episode_index": (int(task[1:]) - 1) * 50 + local_episode_index,
            "scene_seed": seed, "frames": row["frames"], "raw_directory": raw,
            "source_metadata": source}


def episode_metadata():
    import pyarrow.parquet as pq
    result = {}
    for path in sorted((DATASET / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            result[int(row["episode_index"])] = row
    return result


def _video_rgb(meta, camera, frame_index):
    """Offline PyAV fallback over only the original merged training videos."""
    import av
    from PIL import Image
    key = f"videos/observation.images.{camera}"
    path = DATASET / (f"videos/observation.images.{camera}/"
                      f"chunk-{meta[key + '/chunk_index']:03d}/"
                      f"file-{meta[key + '/file_index']:03d}.mp4")
    timestamp = meta[key + "/from_timestamp"] + frame_index / 15
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        container.seek(max(0, int((timestamp - 1) / stream.time_base)), stream=stream)
        best = None
        best_error = float("inf")
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            error = abs(float(frame.pts * stream.time_base) - timestamp)
            if error < best_error:
                best, best_error = frame, error
            if float(frame.pts * stream.time_base) > timestamp + 1 / 15:
                break
        if best is None or best_error > 0.5 / 15 + 0.001:
            raise ValueError(f"Video timestamp mismatch {path}: {timestamp}")
        return Image.fromarray(best.to_ndarray(format="rgb24")), str(path)


def render_episode_montage(task, local_episode_index, frames, output_dir=None,
                           cameras=("front", "left"), name=None, columns=6):
    """Return a JPEG path and adjacent source manifest, without loading actions.

    Every camera/frame uses original training PNGs when present, otherwise the
    corresponding merged training video. The caller must actually inspect the
    rendered image before recording checked_frames in a visual annotation.
    """
    from PIL import Image, ImageDraw
    identity = training_episode(task, int(local_episode_index))
    frames = sorted(set(map(int, frames)))
    if not frames or frames[0] < 0 or frames[-1] >= identity["frames"]:
        raise ValueError("Frame outside episode")
    if any(camera not in CAMERA_RAW for camera in cameras):
        raise ValueError("Unsupported camera")
    output_dir = Path(output_dir or RUN / "label_audit")
    output_dir.mkdir(parents=True, exist_ok=True)
    name = name or f"{task}_ep{local_episode_index:02d}_{frames[0]:04d}_{frames[-1]:04d}"
    if Path(name).name != name:
        raise ValueError("Montage name must be a basename")
    columns = min(columns, len(frames))
    groups = (len(frames) + columns - 1) // columns
    width, height = 320, 280
    canvas = Image.new("RGB", (columns * width, groups * len(cameras) * height), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    records = []
    meta = None
    for position, frame_index in enumerate(frames):
        group, col = divmod(position, columns)
        for row, camera in enumerate(cameras):
            source = identity["raw_directory"] / CAMERA_RAW[camera] / f"{frame_index:06d}.png"
            if source.exists():
                with Image.open(source) as original:
                    im = original.convert("RGB")
                source_name = str(source)
            else:
                if meta is None:
                    meta = episode_metadata()[identity["merged_episode_index"]]
                im, source_name = _video_rgb(meta, camera, frame_index)
            im.thumbnail((width - 4, height - 28))
            x = col * width
            y = (group * len(cameras) + row) * height
            canvas.paste(im, (x + (width - im.width) // 2, y + 24))
            draw.text((x + 5, y + 5), f"{task} ep{local_episode_index} frame{frame_index} {camera}", fill="black")
            records.append({"frame_index": frame_index, "camera": camera, "source_path": source_name})
    output = output_dir / f"{name}.jpg"
    canvas.save(output, quality=92)
    manifest = {key: value for key, value in identity.items() if key != "raw_directory"}
    manifest["source_metadata"] = str(manifest["source_metadata"])
    manifest.update({"frames_rendered": frames, "cameras": list(cameras), "records": records,
                     "image_path": str(output.resolve()), "image_sha256": sha256(output),
                     "source_policy": "original training RGB only; no actions or hidden simulator state"})
    write_json(output.with_suffix(".json"), manifest)
    return output


def apply_interval(targets, valid, offset, length, column, start, end, value, checked):
    """Apply a reviewed interval, rejecting bounds errors and disagreements."""
    if value not in (0, 1) or not 0 <= start < end <= length:
        raise ValueError("Invalid annotation value or interval")
    checked = sorted(set(checked))
    if len(checked) < 3 or checked[0] != start or checked[-1] != end - 1:
        raise ValueError("Need >=3 checked frames including both interval endpoints")
    if any(not start <= frame < end for frame in checked):
        raise ValueError("Checked frame outside annotation interval")
    selection = slice(offset + start, offset + end)
    if np.any(valid[selection, column] & (targets[selection, column] != value)):
        raise ValueError("Conflicting labels for the same frame and target")
    targets[selection, column] = value
    valid[selection, column] = True


def assemble(annotation_paths, output=RUN / "labels.npz", *, allow_partial=False, validate_only=False):
    import pyarrow.parquet as pq
    info = json.loads((DATASET / "meta/info.json").read_text())
    if (info["total_frames"], info["total_episodes"], info["fps"]) != (188315, 500, 15):
        raise ValueError("Original dataset identity mismatch")
    rows = episode_metadata()
    if set(rows) != set(range(500)):
        raise ValueError("Expected original 500 episodes")
    index_columns = ["index", "episode_index", "frame_index", "task_index"]
    indexes = {key: [] for key in index_columns}
    data_files = sorted((DATASET / "data").rglob("*.parquet"))
    for path in data_files:
        values = pq.read_table(path, columns=index_columns).to_pydict()
        for key in indexes:
            indexes[key].extend(values[key])
    indexes = {key: np.asarray(value) for key, value in indexes.items()}
    if not np.array_equal(indexes["index"], np.arange(188315)):
        raise ValueError("Dataset row order is not canonical global-index order")
    for episode, meta in rows.items():
        begin, end = meta["dataset_from_index"], meta["dataset_to_index"]
        if end - begin != meta["length"]:
            raise ValueError("Episode length mismatch")
        if not (np.all(indexes["episode_index"][begin:end] == episode)
                and np.all(indexes["task_index"][begin:end] == episode // 50)
                and np.array_equal(indexes["frame_index"][begin:end], np.arange(end - begin))):
            raise ValueError("Task/episode/frame mapping mismatch")
    targets = np.zeros((188315, len(TARGET_NAMES)), dtype=np.float32)
    valid = np.zeros(targets.shape, dtype=bool)
    reviewed = set()
    annotation_records = []
    source_records = []
    evidence_records = {}
    for source in annotation_paths:
        source = Path(source).resolve()
        document = json.loads(source.read_text())
        if document.get("schema_version") != 1 or document.get("target_names") != TARGET_NAMES:
            raise ValueError(f"Annotation schema mismatch: {source}")
        source_records.append({"path": str(source), "sha256": sha256(source)})
        for item in document["annotations"]:
            task, local = item["task"], item["local_episode_index"]
            identity = training_episode(task, local)
            episode = identity["merged_episode_index"]
            if item["merged_episode_index"] != episode:
                raise ValueError("Local-to-merged episode mapping mismatch")
            if item["target"] not in TARGET_NAMES or not item.get("reason", "").strip():
                raise ValueError("Unknown target or missing visual rationale")
            if rows[episode]["length"] != identity["frames"]:
                raise ValueError("Raw-to-merged episode length mismatch")
            rendered = set()
            if not item.get("evidence_paths"):
                raise ValueError("Missing RGB evidence")
            for evidence_path in item["evidence_paths"]:
                evidence = Path(evidence_path).resolve()
                if not evidence.is_relative_to((RUN / "label_audit").resolve()):
                    raise ValueError("Evidence must be in this run's training RGB audit directory")
                source_manifest = evidence.with_suffix(".json")
                evidence_meta = json.loads(source_manifest.read_text())
                if (evidence_meta["task"] != task
                        or evidence_meta["local_episode_index"] != local
                        or evidence_meta["merged_episode_index"] != episode
                        or evidence_meta["scene_seed"] != identity["scene_seed"]):
                    raise ValueError("Evidence episode/seed identity mismatch")
                digest = sha256(evidence)
                if digest != evidence_meta["image_sha256"]:
                    raise ValueError("Evidence image changed after rendering")
                if not {"front", "left"}.issubset(evidence_meta["cameras"]):
                    raise ValueError("Both front and active wrist views are required")
                for record in evidence_meta["records"]:
                    original = Path(record["source_path"]).resolve()
                    allowed_png = identity["raw_directory"]
                    allowed_video = (DATASET / "videos").resolve()
                    if not (original.is_relative_to(allowed_png) or original.is_relative_to(allowed_video)):
                        raise ValueError("Non-training RGB evidence source")
                    if not original.is_file() or original.suffix.lower() not in {".png", ".mp4"}:
                        raise ValueError("Missing or non-RGB evidence source")
                rendered.update(evidence_meta["frames_rendered"])
                evidence_records[str(evidence)] = {"image_sha256": digest,
                                                     "source_manifest_sha256": sha256(source_manifest)}
            if not set(item["checked_frames"]).issubset(rendered):
                raise ValueError("Checked frame was not rendered in supplied evidence")
            apply_interval(targets, valid, rows[episode]["dataset_from_index"], identity["frames"],
                           TARGET_NAMES.index(item["target"]), item["start_frame"],
                           item["end_frame_exclusive"], item["value"], item["checked_frames"])
            reviewed.add((task, local))
            annotation_records.append({**item, "annotation_source": str(source)})
    expected = {(task, local) for task in PILOT_TASKS for local in PILOT_EPISODES}
    if not allow_partial and reviewed != expected:
        raise ValueError(f"Missing pilot annotations: {sorted(expected - reviewed)}")
    counts = {}
    for split, selected in (("train", {0, 10, 20, 30, 40}), ("aux_validation", {45, 49})):
        counts[split] = {}
        for task in sorted(PILOT_TASKS):
            episode_ids = [(int(task[1:]) - 1) * 50 + local for local in selected]
            selected_rows = np.isin(indexes["episode_index"], episode_ids)
            counts[split][task] = {name: {"positive": int(np.sum(valid[selected_rows, k] & (targets[selected_rows, k] == 1))),
                                               "negative": int(np.sum(valid[selected_rows, k] & (targets[selected_rows, k] == 0)))}
                                        for k, name in enumerate(TARGET_NAMES)}
    if not allow_partial:
        for split in counts.values():
            for task in split.values():
                if any(min(values.values()) == 0 for values in task.values()):
                    raise ValueError("Each task/target/split needs reviewed positive and negative frames")
    allowed_episodes = [(int(task[1:]) - 1) * 50 + local for task, local in expected]
    if valid[~np.isin(indexes["episode_index"], allowed_episodes)].any():
        raise ValueError("Labels escaped the predeclared pilot episodes")
    if np.any(targets[~valid] != 0):
        raise ValueError("Unknown values must have value zero and validity false")
    output = Path(output).resolve()
    if output.is_relative_to(DATASET.resolve()):
        raise ValueError("Cannot write into original dataset")
    result = {"status": "PASS", "schema_version": 1, "dataset_root": str(DATASET),
              "dataset_info_sha256": sha256(DATASET / "meta/info.json"),
              "dataset_index_sources": {str(path): sha256(path) for path in data_files},
              "target_names": TARGET_NAMES, "shape": list(targets.shape),
              "valid_entries": int(valid.sum()), "reviewed_episode_count": len(reviewed),
              "counts": counts, "annotation_sources": source_records, "evidence": evidence_records,
              "annotations": annotation_records, "labels_path": str(output),
              "annotation_method": "RGB-only manual weak interval labels; >=3 inspected frames including endpoints; intervening frames inferred, not exhaustively verified",
              "unknown_policy": "All unannotated frame/target pairs have targets=0 and valid=False; unknown is not a negative label",
              "target_definitions": {TARGET_NAMES[0]: "Visible unsupported target object moving with left hand; fixture handle/knob contact is not object held",
                                     TARGET_NAMES[1]: "Visible target object placed in the goal support/container and released with hand withdrawing; not exact simulator success"},
              "prohibited_label_sources": ["action/gripper command", "oracle phase", "hidden simulator object state", "normalized elapsed time", "evaluation data"],
              "aux_training_local_episodes": [0, 10, 20, 30, 40],
              "aux_validation_local_episodes": [45, 49],
              "validation_caveat": "Held-out from new observer and continuation updates; original 25k policy previously saw all 500 action demonstrations",
              "partial": allow_partial}
    if not validate_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, target_names=np.asarray(TARGET_NAMES), targets=targets, valid=valid)
        temporary.replace(output)
        result["labels_sha256"] = sha256(output)
        with np.load(output, allow_pickle=False) as loaded:
            if not (np.array_equal(loaded["targets"], targets) and np.array_equal(loaded["valid"], valid)
                    and loaded["targets"].dtype == np.float32 and loaded["valid"].dtype == np.bool_):
                raise ValueError("Serialized label roundtrip failed")
        write_json(output.with_suffix(".manifest.json"), result)
    return result


def self_test():
    targets = np.zeros((20, 2), dtype=np.float32)
    valid = np.zeros((20, 2), dtype=bool)
    apply_interval(targets, valid, 5, 10, 0, 2, 5, 1, [2, 3, 4])
    assert valid[:, 0].sum() == 3 and valid[7:10, 0].all()
    assert not valid[:7].any() and not valid[10:].any() and not valid[:, 1].any()
    cases = [(-1, 3, 0, [0, 1, 2]), (8, 11, 0, [8, 9, 10]),
             (0, 3, 2, [0, 1, 2]), (0, 5, 0, [0, 2]),
             (0, 5, 0, [0, 1, 3]), (2, 5, 0, [2, 3, 4])]
    for start, end, value, checked in cases:
        try:
            apply_interval(targets, valid, 5, 10, 0, start, end, value, checked)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected rejection: {(start, end, value, checked)}")
    assert np.all(targets[~valid] == 0)
    return {"status": "PASS", "checks": 9, "scope": "episode boundaries, sparse unknown mask, missing endpoint checks, nonbinary values, conflict rejection"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=RUN / "labels.npz")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False))
    if args.annotations:
        result = assemble(args.annotations, args.output, allow_partial=args.allow_partial,
                          validate_only=args.validate_only)
        print(json.dumps({key: result[key] for key in ("status", "shape", "valid_entries", "reviewed_episode_count", "counts", "labels_path")}, ensure_ascii=False, indent=2))
    elif not args.self_test:
        parser.error("Provide --annotations (repeatable) or --self-test")


if __name__ == "__main__":
    main()

