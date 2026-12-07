#!/usr/bin/env python3
"""Check a merged dataset against its source datasets, including sampled video reads."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def verify(root, inputs):
    merged = LeRobotDataset("local/RBY1-T1-T10-Oracle", root=root,
                           download_videos=False, video_backend="pyav")
    data = pd.read_parquet(root / "data").sort_values("index").reset_index(drop=True)
    episodes = pd.read_parquet(root / "meta/episodes").sort_values("episode_index")
    expected_frames = sum(json.loads((p / "meta/info.json").read_text())["total_frames"] for p in inputs)
    expected_episodes = sum(json.loads((p / "meta/info.json").read_text())["total_episodes"] for p in inputs)
    assert len(data) == merged.meta.total_frames == expected_frames
    assert len(episodes) == merged.meta.total_episodes == expected_episodes
    assert np.array_equal(data["index"].to_numpy(), np.arange(expected_frames))
    assert np.array_equal(episodes["episode_index"].to_numpy(), np.arange(expected_episodes))
    assert merged.fps == 15 and merged.meta.robot_type == "rby1"
    frame_offset = episode_offset = sample_count = 0
    all_instructions = set()
    source_results = []
    max_video_mse = 0.0
    for source_root in inputs:
        source = LeRobotDataset("local/oracle-source", root=source_root,
                               download_videos=False, video_backend="pyav")
        src = pd.read_parquet(source_root / "data").sort_values("index").reset_index(drop=True)
        dst = data.iloc[frame_offset:frame_offset + len(src)]
        src_episodes = pd.read_parquet(source_root / "meta/episodes").sort_values("episode_index")
        assert merged.features == source.features and source.fps == merged.fps
        for key in ("action", "observation.state"):
            a, b = np.stack(src[key]), np.stack(dst[key])
            assert np.isfinite(a).all() and np.array_equal(a, b), (source_root, key)
        for key in ("frame_index", "timestamp"):
            assert np.array_equal(src[key].to_numpy(), dst[key].to_numpy()), (source_root, key)
        assert np.array_equal(src["episode_index"].to_numpy() + episode_offset, dst["episode_index"].to_numpy())
        source_names = {int(i): name for name, i in zip(source.meta.tasks.index, source.meta.tasks["task_index"])}
        merged_names = {int(i): name for name, i in zip(merged.meta.tasks.index, merged.meta.tasks["task_index"])}
        assert src["task_index"].map(source_names).tolist() == dst["task_index"].map(merged_names).tolist()
        all_instructions.update(source_names.values())
        for index, ep in enumerate(src_episodes.to_dict("records")):
            dest_ep = episodes.iloc[episode_offset + index]
            for key in ("dataset_from_index", "dataset_to_index"):
                assert int(dest_ep[key]) == int(ep[key]) + frame_offset
            assert int(dest_ep["length"]) == int(ep["length"])
            for key in merged.meta.video_keys:
                video = root / merged.meta.info["video_path"].format(
                    video_key=key, chunk_index=int(dest_ep[f"videos/{key}/chunk_index"]),
                    file_index=int(dest_ep[f"videos/{key}/file_index"]))
                assert video.is_file() and video.stat().st_size > 0, video
                duration = dest_ep[f"videos/{key}/to_timestamp"] - dest_ep[f"videos/{key}/from_timestamp"]
                assert abs(duration - int(ep["length"]) / merged.fps) < 0.02
        # Probe both ends of each source dataset, including task-boundary video offsets.
        for ep in src_episodes.iloc[sorted({0, len(src_episodes) - 1})].to_dict("records"):
            start, stop = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
            for idx in sorted({start, (start + stop - 1) // 2, stop - 1}):
                a, b = source[idx], merged[frame_offset + idx]
                assert a["task"] == b["task"]
                for key in merged.meta.video_keys:
                    mse = float(((a[key] - b[key]) ** 2).mean())
                    max_video_mse = max(max_video_mse, mse)
                    assert mse < 1e-6, (source_root, idx, key, mse)
                    sample_count += 1
        source_results.append({"source": str(source_root), "episodes": len(src_episodes), "frames": len(src)})
        frame_offset += len(src)
        episode_offset += len(src_episodes)
        print(f"VERIFIED {source_root}: {len(src_episodes)} episodes, {len(src)} frames", flush=True)
    assert set(merged.meta.tasks.index) == all_instructions
    assert merged.meta.info["total_tasks"] == len(all_instructions)
    return {"status": "PASS", "root": str(root), "episodes": expected_episodes,
            "frames": expected_frames, "tasks": len(all_instructions), "fps": merged.fps,
            "numeric_arrays_exact_to_sources": True, "episode_indices_and_task_mapping_match": True,
            "video_references_and_durations_valid": True, "sampled_video_images": sample_count,
            "max_sampled_video_mse": max_video_mse, "sources": source_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, nargs="+", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.inputs)
    temporary = args.report.with_name(args.report.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
