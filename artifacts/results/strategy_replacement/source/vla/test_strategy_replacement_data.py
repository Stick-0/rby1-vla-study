#!/usr/bin/env python3
"""CPU-only dataset composition, normalizer, gating and own-checkpoint tests."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import prepare_strategy_replacement as prep
import train_strategy_replacement as training


class StrategyDataTests(unittest.TestCase):
    def test_01_actual500_hardlink_composition(self):
        with tempfile.TemporaryDirectory(prefix="strategy-view-cpu-", dir=prep.ROOT / "vla/runs") as temporary:
            root = Path(temporary); prep.configure_cache(root)
            sources = []
            for task in prep.TASKS:
                source = prep.source_dataset(prep.ORIGINAL / task / "oracle", task, 50)
                # This test exercises layout only; these remain original demos,
                # never a completed replacement-collection receipt.
                source["origin"] = "original_fixture"; sources.append(source)
            output = root / "dataset"
            result = prep.assemble_view(sources, output)
            self.assertEqual((result["episodes"], result["frames"], result["tasks"]), (500, 188315, 10))
            self.assertEqual(len(result["links"]), 1500)
            data = pd.read_parquet(output / "data"); episodes = pd.read_parquet(output / "meta/episodes")
            self.assertTrue(np.array_equal(data["index"], np.arange(188315)))
            self.assertTrue(np.array_equal(episodes["episode_index"], np.arange(500)))
            offset = 0
            for source in sources:
                stop = offset + len(source["data"])
                for key in ("action", "observation.state"):
                    self.assertTrue(np.array_equal(np.stack(data.iloc[offset:stop][key]), np.stack(source["data"][key])))
                offset = stop
            for row in result["links"]:
                before, after = Path(row["source"]), output / row["destination"]
                self.assertEqual(before.stat().st_ino, after.stat().st_ino)
                self.assertEqual(before.stat().st_mtime_ns, row["mtime_ns"])
            # The same official aggregation gives the original merged statistics.
            stats = prep.read(output / "meta/stats.json")
            original_stats = prep.read(prep.ORIGINAL / "merged/RBY1-T1-T10-Oracle/meta/stats.json")
            for key in ("action", "observation.state"):
                for statistic in ("mean", "std"):
                    self.assertTrue(np.array_equal(np.asarray(stats[key][statistic]), np.asarray(original_stats[key][statistic])))
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            merged = LeRobotDataset(prep.REPO_ID, root=output, video_backend="pyav", download_videos=False)
            offset = 0
            for source in sources:
                if source["task"] in ("T1", "T3", "T7", "T10"):
                    original = LeRobotDataset("local/strategy-fixture-source", root=source["root"], video_backend="pyav", download_videos=False)
                    for index in (0, len(original) - 1):
                        a, b = original[index], merged[offset + index]
                        self.assertEqual(a["task"], b["task"])
                        for key in original.meta.video_keys: self.assertTrue(torch.equal(a[key], b[key]))
                offset += len(source["data"])
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.configs.train import TrainPipelineConfig
            from lerobot.configs.types import PolicyFeature, FeatureType
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.datasets.factory import make_dataset
            cfg = PreTrainedConfig.from_pretrained(prep.PUBLIC_BASE, local_files_only=True); cfg.device = "cpu"
            cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(16,))}
            train = TrainPipelineConfig.from_pretrained(prep.BASELINE, local_files_only=True); train.policy = cfg
            train.dataset.root = str(output); train.dataset.repo_id = prep.REPO_ID
            actual = make_dataset(train)
            pre, post = make_pre_post_processors(cfg, pretrained_path=str(prep.PUBLIC_BASE),
                preprocessor_overrides={"device_processor": {"device": "cpu"}, "rename_observations_processor": {"rename_map": prep.RENAME},
                    "normalizer_processor": {"stats": actual.meta.stats, "features": {**cfg.input_features, **cfg.output_features}, "norm_map": cfg.normalization_mapping}},
                postprocessor_overrides={"unnormalizer_processor": {"stats": actual.meta.stats, "features": cfg.output_features, "norm_map": cfg.normalization_mapping}})
            training.processor_checks(pre, post, stats)
            from torch.utils.data import DataLoader, Subset
            raw = next(iter(DataLoader(Subset(actual, [0, 257]), batch_size=2, num_workers=0)))
            processed = pre(raw); recovered = post(processed["action"])
            self.assertEqual(tuple(raw["observation.state"].shape), (2, 1, 16))
            self.assertEqual(tuple(raw["action"].shape), (2, 50, 16))
            self.assertEqual(int(raw["action_is_pad"][1].sum()), 49)
            self.assertTrue(torch.allclose(recovered, raw["action"], atol=2e-6, rtol=0))
            processor_dir = root / "processors"; pre.save_pretrained(processor_dir); post.save_pretrained(processor_dir)
            training.saved_processors(processor_dir, stats)
            self.assertFalse(torch.cuda.is_initialized())

    def test_02_exact206_selection_and_replacement_gates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection = {"status": "complete", "tasks": {t: {"episodes": [
                {"seed": i, "raw_episode_id": f"{t}-{i}"} for i in range(50)]} for t in prep.REPLACED}}
            prep.write(root / "collection_manifest.json", collection)
            def old(path, task, count): return dict(task=task, count=count)
            def new(entry, task, run): return dict(task=task, seed=entry["seed"], origin="strategy_replacement")
            with patch.object(prep, "source_dataset", side_effect=old), patch.object(prep, "verify_commit", side_effect=new):
                selected = prep.select_sources(root)
                self.assertEqual(len(selected), 206)
                self.assertEqual(sum(s["origin"] == "original" for s in selected), 6)
                collection["tasks"]["T3"]["episodes"][1]["seed"] = 0
                prep.write(root / "collection_manifest.json", collection)
                with self.assertRaisesRegex(ValueError, "exactly50"): prep.select_sources(root)
                collection["tasks"]["T3"]["episodes"][1]["seed"] = 100000
                prep.write(root / "collection_manifest.json", collection)
                with self.assertRaisesRegex(ValueError, "Evaluation seed"): prep.select_sources(root)
                collection["status"] = "collecting"; prep.write(root / "collection_manifest.json", collection)
                with self.assertRaisesRegex(ValueError, "complete"): prep.select_sources(root)

    def test_03_checkpoint_retention_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary); output = run / "train"; parent = output / "checkpoints"
            first, latest = parent / "005000", parent / "010000"
            for directory in (first, latest):
                (directory / "pretrained_model").mkdir(parents=True)
                prep.write(directory / "pretrained_model" / prep.MODEL_MANIFEST, {"fixture": True})
            (parent / "last").symlink_to(latest.name)
            def verify(model, *_): return {"completed_steps": int(model.parent.name), "model_sha256": "fixture"}
            with patch.object(training, "verify_checkpoint", side_effect=verify):
                training.retire_older_checkpoints(output, latest, run, {}, "official")
                self.assertFalse(first.exists()); self.assertTrue(latest.exists())
                self.assertEqual(prep.read(output / "checkpoint_retention.json")["retired"][0]["completed_steps"], 5000)
                foreign = parent / "unrelated"; foreign.mkdir()
                with self.assertRaisesRegex(ValueError, "Unrecognized"): training.retire_older_checkpoints(output, latest, run, {}, "official")
                self.assertTrue(foreign.exists())

    def test_04_retained_numeric_commit_after_png_cleanup(self):
        with tempfile.TemporaryDirectory(prefix="strategy-commit-cpu-", dir=prep.ROOT / "vla/runs") as temporary:
            run = Path(temporary); base = run / "oracles/T3/episodes/seed000000"
            dataset = base / "dataset"; raw = base / "raw/episode-fixture"
            raw.mkdir(parents=True); (dataset / "meta/episodes/chunk-000").mkdir(parents=True)
            (dataset / "data/chunk-000").mkdir(parents=True)
            source = prep.source_dataset(prep.ORIGINAL / "T3/oracle", "T3", 50)
            history = deepcopy(source["history"][0]); original_raw = Path(history["raw_directory"])
            for name in ("episode.json", "trajectory.npz", "initial_state.json"):
                shutil.copyfile(original_raw / name, raw / name)
            history["raw_directory"] = str(raw)
            data = source["data"][source["data"]["episode_index"] == 0]
            episode = source["episodes"].iloc[:1]
            data.to_parquet(dataset / "data/chunk-000/file-000.parquet", index=False)
            episode.to_parquet(dataset / "meta/episodes/chunk-000/file-000.parquet", index=False)
            for name in ("stats.json", "tasks.parquet", "keyboard_collection.json"):
                shutil.copyfile(source["root"] / "meta" / name, dataset / "meta" / name)
            info = deepcopy(source["info"]); info.update(total_episodes=1, total_frames=len(data), splits={"train": "0:1"})
            prep.write(dataset / "meta/info.json", info); prep.write(dataset / "meta/keyboard_episodes.json", [history])
            for key, value in info["features"].items():
                if value["dtype"] == "video":
                    relative = info["video_path"].format(video_key=key, chunk_index=0, file_index=0)
                    target = dataset / relative; target.parent.mkdir(parents=True)
                    os.link(source["root"] / relative, target)
            validation = dict(episodes=1, frames=len(data), fps=15, format="rby1", numeric_arrays_exact_to_raw=True,
                              all_video_frame_counts_match=True, max_raw_to_video_mse=1.0)
            prep.write(base / "validation.json", validation)
            commit = dict(status="PASS", task="T3", seed=0, frames=len(data), raw_directory=str(raw),
                dataset_directory=str(dataset), strategy_report={"passed": True}, validation_sha256=prep.sha(base / "validation.json"),
                artifact_sha256={str(path.relative_to(base)): prep.sha(path) for path in base.rglob("*") if path.is_file()})
            prep.write(base / "commit.json", commit)
            entry = dict(seed=0, raw_episode_id=history["raw_episode_id"], success_original=True, strategy_valid=True,
                dataset_directory=str(dataset), raw_directory=str(raw), commit_path=str(base / "commit.json"),
                commit_sha256=prep.sha(base / "commit.json"), validation_receipt={"path": str(base / "validation.json"), "sha256": prep.sha(base / "validation.json")})
            verified = prep.verify_commit(entry, "T3", run)
            self.assertEqual(len(verified["history"]), 1)
            self.assertEqual(verified["origin"], "strategy_replacement")
            self.assertFalse(list(raw.rglob("*.png")))
            (raw / "episode.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "artifact changed"): prep.verify_commit(entry, "T3", run)


if __name__ == "__main__": unittest.main(verbosity=2)
