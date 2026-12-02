"""Meaningful storage checks without starting Isaac Sim."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent / "lightwheel_rby1_transfer"
sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "vla_lab/scripts")]
from recovery_recorder import RecoveryRecorder


def run():
    with tempfile.TemporaryDirectory(prefix="recovery-recorder-") as tmp:
        root = Path(tmp)
        metadata = {"task": "T1", "cameras": ["front"], "width": 4, "height": 3}
        recorder = RecoveryRecorder(root / "raw", metadata, root / "incomplete")
        recorder.start({"seed": 1})
        for value in (0, 0, 1):
            recorder.append({"success_original": np.array([value]), "action": np.array([recorder.count])},
                            {"front": np.full((3, 4, 3), recorder.count, dtype=np.uint8)})
        recorder.event({"event": "retry", "frame": 1})
        recorder.checkpoint()
        assert np.load(recorder.path / "trajectory.partial.npz")["action"].shape == (3, 1)
        saved = recorder.save(success_original=True)
        data = np.load(saved / "trajectory.npz")
        assert data["success_original"].reshape(-1).tolist() == [0, 0, 1]
        assert data["action"].reshape(-1).tolist() == [0, 1, 2]
        assert len(list((saved / "front").glob("*.png"))) == 3
        assert (saved / "recovery_events.jsonl").exists()
        recorder.start({"seed": 2})
        recorder.append({"success_original": np.array([0]), "action": np.array([7])},
                        {"front": np.zeros((3, 4, 3), dtype=np.uint8)})
        recorder.close()
        archives = list((root / "incomplete").glob("attempt-*"))
        assert len(archives) == 1
        assert np.load(archives[0] / "trajectory.npz")["action"].item() == 7
        assert json.loads((archives[0] / "episode.json").read_text())["eligible_for_training"] is False
        assert len(list((root / "raw").glob("episode-*"))) == 1
        assert not list((root / "raw").glob("pending-*"))
    print("PASS: failed prefix retained; success label intact; checkpoint valid; interrupted data archived, never discarded")


if __name__ == "__main__":
    run()
