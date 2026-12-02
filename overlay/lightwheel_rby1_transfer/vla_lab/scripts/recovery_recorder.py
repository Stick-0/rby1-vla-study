"""Journal that never deletes interrupted or unsuccessful simulator trajectories."""
import json
import os
import time
from pathlib import Path

import numpy as np
from keyboard_recorder import EpisodeRecorder


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


class RecoveryRecorder(EpisodeRecorder):
    def __init__(self, root, metadata, archive_root):
        super().__init__(root, metadata)
        self.archive_root = Path(archive_root)
        self.archive_root.mkdir(parents=True, exist_ok=True)

    def start(self, initial_state):
        super().start(initial_state)
        atomic_json(self.path / "episode.json", {
            **self.metadata, "episode_id": self.id, "status": "recording",
            "success": False, "frames": 0,
        })

    def event(self, row):
        with (self.path / "recovery_events.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def checkpoint(self):
        if not self.active or not self.count:
            return
        self.flush()
        temp = self.path / "trajectory.partial.tmp.npz"
        np.savez_compressed(temp, **{k: np.stack(v) for k, v in self.arrays.items()})
        os.replace(temp, self.path / "trajectory.partial.npz")
        atomic_json(self.path / "checkpoint.json", {"frames": self.count, "time": time.time()})

    def archive(self, reason):
        if not self.active:
            return None
        self.flush()
        if self.count:
            np.savez_compressed(self.path / "trajectory.npz",
                                **{k: np.stack(v) for k, v in self.arrays.items()})
        observed = any(bool(v[0]) for v in self.arrays.get("success_original", []))
        atomic_json(self.path / "episode.json", {
            **self.metadata, "episode_id": self.id, "saved_time_unix": time.time(),
            "frames": self.count, "status": "quarantined", "success": False,
            "success_original": observed, "archive_reason": reason,
            "eligible_for_training": False,
        })
        destination = self.archive_root / ("attempt-" + self.id)
        self.path.rename(destination)
        self.active = False
        self.arrays = {}
        return destination

    def discard(self):
        # Override both explicit discard and EpisodeRecorder.close's discard call.
        return self.archive("recorder_closed_with_incomplete_episode")

    def save(self, success_original=False, smoke=False):
        destination = super().save(success_original, smoke)
        if destination:
            (destination / "trajectory.partial.npz").unlink(missing_ok=True)
        return destination
