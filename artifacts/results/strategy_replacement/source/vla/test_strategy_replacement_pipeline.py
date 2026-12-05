"""Crash/ownership and queue gates; no simulator/CUDA initialization."""
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_replacement_io import read,write,sha,clean_raw_pngs,check_commit,task_manifest
from export_strategy_episode import export_one
from run_strategy_replacement_pipeline import parent_ready,quarantine_partial_evaluation,read_progress

class StrategyPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="strategy-io-",dir="/tmp")
        self.run=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()

    def fixture(self):
        base=self.run / "oracles/T3/episodes/seed000000"
        raw=base / "raw/episode-abc";raw.mkdir(parents=True)
        write(raw / "episode.json",dict(episode_id="abc",status="saved",success_original=True,
              frames=3,cameras=["first_person","left_hand","right_hand"]))
        (raw / "trajectory.npz").write_bytes(b"retained numeric fixture")
        for c in read(raw / "episode.json")["cameras"]:
            (raw / c).mkdir()
            for i in range(3): (raw / c / f"{i:06d}.png").write_bytes(b"temporary image fixture")
        dataset=base / "dataset/meta";dataset.mkdir(parents=True)
        write(dataset / "info.json",dict(total_episodes=1))
        write(base / "attempt.json",dict(task="T3",seed=0,success_original=True,self_contacts={},
              strategy_report=dict(passed=True),raw_directory=str(raw)))
        write(base / "validation.json",dict(episodes=1,frames=3,fps=15,format="rby1",
              numeric_arrays_exact_to_raw=True,all_video_frame_counts_match=True,max_raw_to_video_mse=1.))
        files=[raw / "episode.json",raw / "trajectory.npz",dataset / "info.json",base / "validation.json",base / "attempt.json"]
        write(base / "export_verified.json",dict(status="PASS",cleanup_policy="fixture validated before cleanup",
              artifact_sha256={str(p.relative_to(base)):sha(p) for p in files}))
        return base,raw

    def test_resume_after_validation_before_or_during_cleanup(self):
        base,raw=self.fixture()
        (raw / "first_person/000000.png").unlink()  # interrupted cleanup
        entry=export_one(self.run,base)
        self.assertTrue(entry["strategy_valid"])
        self.assertFalse(list(raw.rglob("*.png")))
        original=sha(base / "commit.json")
        self.assertEqual(export_one(self.run,base),entry)
        self.assertEqual(sha(base / "commit.json"),original)
        self.assertEqual(task_manifest(base.parents[1],"T3",1)["status"],"complete")
        (raw / "trajectory.npz").write_bytes(b"tampered")
        with self.assertRaises(ValueError):check_commit(base / "commit.json")

    def test_changed_validated_bytes_refuse_cleanup(self):
        base,raw=self.fixture();(raw / "trajectory.npz").write_bytes(b"bad")
        with self.assertRaises(ValueError):export_one(self.run,base)
        self.assertEqual(len(list(raw.rglob("*.png"))),9)
        self.assertFalse((base / "commit.json").exists())

    def test_cleanup_cannot_follow_external_symlink(self):
        base,raw=self.fixture()
        original=self.run / "original.png";original.write_bytes(b"original")
        (raw / "first_person/000003.png").symlink_to(original)
        with self.assertRaises(ValueError):clean_raw_pngs(raw,base)
        self.assertEqual(original.read_bytes(),b"original")

    def test_failure_never_exports(self):
        base,raw=self.fixture();attempt=read(base / "attempt.json");attempt["strategy_report"]["passed"]=False
        write(base / "attempt.json",attempt)
        with self.assertRaises(ValueError):export_one(self.run,base)
        self.assertEqual(len(list(raw.rglob("*.png"))),9)

    def test_parent_gate_requires_eval_and_publication(self):
        write(self.run / "status.json",dict(status="running",evaluation=dict(evaluated=249)))
        self.assertFalse(parent_ready(self.run)[0])
        write(self.run / "status.json",dict(status="complete",evaluation=dict(evaluated=250)))
        write(self.run / "publication_receipt.json",dict(status="pending"))
        with self.assertRaises(ValueError):parent_ready(self.run)
        write(self.run / "publication_receipt.json",dict(status="complete"))
        write(self.run / "stages/analysis.json",dict(status="PASS"))
        self.assertTrue(parent_ready(self.run)[0])

    def test_partial_task_preserved_before_replay(self):
        directory=self.run / "eval/T1";directory.mkdir(parents=True)
        write(directory / "episodes.json",[dict(seed=100000,success=False)])
        quarantine_partial_evaluation(self.run,"T1")
        self.assertFalse(directory.exists())
        self.assertTrue((self.run / "eval_interrupted/T1-000/episodes.json").exists())
        directory.mkdir();write(directory / "summary.json",dict(episodes=25))
        quarantine_partial_evaluation(self.run,"T1")
        self.assertTrue(directory.exists())

    def test_monitoring_partial_json_keeps_last_progress(self):
        path=self.run / "episodes.json";expected=[dict(seed=100000,success=False)]
        write(path,expected);self.assertEqual(read_progress(path,[]),expected)
        path.write_text("[")
        self.assertEqual(read_progress(path,[]),expected)
        with self.assertRaises(ValueError):read(path)  # strict completion checks still fail

    def collector_fixture(self,method_valid_at):
        import numpy as np
        root=Path(__file__).resolve().parents[1]
        sys.path[:0]=[str(root/'lightwheel_rby1_transfer/vla_lab/scripts'),str(root/'lightwheel_rby1_transfer/scripts')]
        import collect_strategy_replacement as collector
        from keyboard_recorder import EpisodeRecorder
        class Success:
            success_original=False;raw_predicate=True
            def update(self):self.success_original=env.time>=1.
            def refresh(self):pass
            def snapshot(self):return dict(success_original=self.success_original)
        class Environment:
            time=0.;self_contact={};scene_contact={}
            success=Success()
            robot=SimpleNamespace(get_joint_velocities=lambda:np.zeros(18))
            def reset(self,seed):self.time=0.
            def recorder_metadata(self,extra):return dict(task='T4',fps=15,cameras=['first_person','left_hand','right_hand'],width=4,height=4)
            def initial_state(self):return dict(seed=0)
            def get_q(self):return np.zeros(18)
            def fk(self,q):return np.zeros(14)
            def action(self,q,goals):return q.copy()
            def capture(self):return ({name:np.zeros((4,4,3),dtype=np.uint8) for name in ('first_person','left_hand','right_hand')},np.zeros(3))
            def apply(self,act):self.time+=1.
        class Oracle:
            stage='drawer:pull';notes={};log=[]
            def __init__(self,env):pass
            def step(self):return {}
            def command_vector(self):return np.zeros(8)
            def metadata(self):return dict(phase='pull')
            def strategy_report(self):return dict(passed=env.time>=method_valid_at)
        env=Environment();directory=self.run/'oracles/T4/episodes/seed000000';directory.mkdir(parents=True)
        with patch.object(collector,'export_episode') as export:
            accepted=collector.one_attempt(env,None,'T4',0,directory,self.run,8,Oracle,EpisodeRecorder,np)
            return accepted,export.call_count,read(directory/'attempt.json')

    def test_success_latch_waits_for_complete_method_gate(self):
        accepted,exports,attempt=self.collector_fixture(5)
        self.assertTrue(accepted);self.assertEqual(exports,1)
        self.assertEqual(attempt['frames'],5)  # latch was already true at frame2
        self.assertFalse(read(Path(attempt['raw_directory'])/'episode.json')['is_smoke_test'])

    def test_latched_success_without_requested_method_never_exports(self):
        accepted,exports,attempt=self.collector_fixture(100)
        self.assertFalse(accepted);self.assertEqual(exports,0)
        self.assertTrue(attempt['success_original']);self.assertFalse(attempt['strategy_report']['passed'])
        raw=Path(attempt['raw_directory'])
        self.assertTrue(read(raw/'episode.json')['is_smoke_test'])
        self.assertFalse(list(raw.rglob('*.png')))

if __name__=="__main__":unittest.main(verbosity=2)
