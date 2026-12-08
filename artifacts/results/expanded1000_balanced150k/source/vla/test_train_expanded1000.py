"""CPU checks for1000-episode composition,150k configuration and exact resume.

No simulator or model forward is run. Actual media/factory checks are performed
by train_expanded1000.py --cpu-check after the new dataset has been prepared.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import train_expanded1000 as trainer
from task_balanced_sampler import ConsumedSampleAudit, sampler_from_dataset


def config_fixture(run=None, *, resume=False, smoke=False):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # Register config.
    from lerobot.configs.train import TrainPipelineConfig
    cfg = TrainPipelineConfig.from_pretrained(trainer.BASELINE, local_files_only=True)
    run = Path(run or trainer.RUN)
    cfg.policy.device = "cuda"  # Requested config only; no CUDA initialization.
    cfg.policy.scheduler_decay_steps = trainer.OFFICIAL_STEPS
    cfg.scheduler.num_decay_steps = trainer.OFFICIAL_STEPS
    cfg.dataset.root = str(run / trainer.DATASET_REL); cfg.dataset.repo_id = trainer.REPO_ID
    cfg.steps = 2 if smoke else trainer.OFFICIAL_STEPS
    cfg.save_freq = 2 if smoke else 5000
    cfg.output_dir = run / ("preflight_train" if smoke else "train")
    cfg.resume = resume
    path = cfg.output_dir / "checkpoints/005000/pretrained_model/train_config.json" if resume else None
    cfg.policy.pretrained_path = path.parent if resume else trainer.PUBLIC_BASE
    cfg.checkpoint_path = path.parent.parent if resume else None
    args = SimpleNamespace(run=run, output=cfg.output_dir, steps=cfg.steps, save_freq=cfg.save_freq,
                           resume=resume, config_path=path, smoke=smoke)
    return cfg, args


def dataset_fixture(run):
    """Actual numeric parquet layout with100 episodes per task and uneven lengths."""
    rows, indices, task_ids, episode_ids, starts, ends = [], [], [], [], [], []
    task_episode_indices, task_frame_ranges, task_frame_counts = {}, {}, {}
    for t in range(10):
        task = f"T{t+1}"; task_episode_indices[task] = []; task_frame_ranges[task] = []; count = 0
        for local in range(100):
            episode = len(rows); length = 3 + t + local % 4; start = len(indices); end = start + length
            rows.append(dict(episode_index=episode, task=task, frames=length,
                             origin="retained_latest500" if local < 50 else "additional_same_strategy"))
            indices.extend(range(start, end)); task_ids.extend([t] * length); episode_ids.extend([episode] * length)
            starts.append(start); ends.append(end); task_episode_indices[task].append(episode)
            task_frame_ranges[task].append([start, end]); count += length
        task_frame_counts[task] = count
    manifest = dict(status="PASS", episodes=1000, frames=len(indices), retained_episodes=500, additional_episodes=500,
                    provenance=rows, task_index_to_task={str(i): f"T{i+1}" for i in range(10)},
                    task_episode_indices=task_episode_indices, task_frame_ranges=task_frame_ranges,
                    task_frame_counts=task_frame_counts)
    dataset = run / trainer.DATASET_REL
    for folder in (dataset / "data/chunk-000", dataset / "meta/episodes/chunk-000"):
        folder.mkdir(parents=True)
    pq.write_table(pa.table({"index": indices, "task_index": task_ids, "episode_index": episode_ids}),
                   dataset / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"episode_index": list(range(1000)), "dataset_from_index": starts, "dataset_to_index": ends}),
                   dataset / "meta/episodes/chunk-000/file-000.parquet")
    trainer.write(run / "dataset_manifest.json", manifest)
    trainer.write(dataset / "meta/stats.json", {})
    return manifest


def checkpoint_fixture(run):
    manifest = dataset_fixture(run)
    cfg, _ = config_fixture(run)
    model = run / "train/checkpoints/005000/pretrained_model"
    model.mkdir(parents=True)
    trainer.write(model / "config.json", cfg.to_dict()["policy"])
    trainer.write(model / "train_config.json", cfg.to_dict())
    (model / "model.safetensors").write_bytes(b"synthetic CPU checkpoint identity; not model weights")
    sampler = sampler_from_dataset(run / trainer.DATASET_REL, total_samples=trainer.OFFICIAL_SAMPLES)
    audit = ConsumedSampleAudit(sampler)
    indices = sampler.indices_at(0, 5000 * 16)
    for offset in range(0, len(indices), 16):
        batch = indices[offset:offset + 16]
        audit.validate_batch({"index": batch, "task_index": sampler.task_indices[batch]}); audit.commit_batch()
    state_root = model.parent / "training_state"; state_root.mkdir()
    trainer.write(state_root / trainer.SAMPLER_STATE, audit.state_dict())
    trainer.write(state_root / "training_step.json", {"step": 5000})
    for name in ("scheduler_state.json", "optimizer_param_groups.json"):
        trainer.write(state_root / name, {})
    for name in ("optimizer_state.safetensors", "rng_state.safetensors"):
        (state_root / name).write_bytes(b"synthetic state identity")
    identity = dict(schema="expanded1000-checkpoint-v1", run_root=str(run), training_mode="official",
        dataset_manifest_sha256=trainer.sha(run / "dataset_manifest.json"), initial_policy_sha256=trainer.PUBLIC_SHA,
        initial_policy_revision=trainer.BASE_REVISION, action_representation="absolute_joint_targets_v1",
        completed_steps=5000, dataset_frames=manifest["frames"], dataset_episodes=1000,
        retained_episodes=500, additional_episodes=500, dataset_root=str(run / trainer.DATASET_REL),
        model_sha256=trainer.sha(model / "model.safetensors"), config_sha256=trainer.sha(model / "config.json"),
        training_config_sha256=trainer.sha(model / "train_config.json"), processor_sha256={},
        stats_sha256=trainer.sha(run / trainer.DATASET_REL / "meta/stats.json"),
        training_state_sha256={p.name: trainer.sha(p) for p in state_root.iterdir()},
        sampler_state=audit.state_dict(), resume_sampler_exact=True)
    trainer.write(model / trainer.MODEL_MANIFEST, identity)
    return model, identity


class Expanded1000Tests(unittest.TestCase):
    def test_full_configuration_only_approved_differences(self):
        for resume, smoke in ((False, False), (True, False), (False, True)):
            cfg, args = config_fixture(resume=resume, smoke=smoke)
            receipt = trainer.config_check(cfg, args)
            self.assertEqual(receipt["status"], "PASS")
            self.assertEqual(receipt["training_steps"], 2 if smoke else 150000)
            self.assertFalse(receipt["full_config_comparison"]["factory_action_feature_resolution_pending"])
        cfg, args = config_fixture(); original = cfg.to_dict()
        for path, value in ((('policy', 'attention_mode'), 'other'), (('optimizer', 'weight_decay'), .1),
                            (('dataset', 'image_transforms', 'enable'), True), (('save_checkpoint',), False),
                            (('policy', 'n_action_steps'), 15), (('scheduler', 'num_decay_steps'), 100000),
                            (('steps',), 100000), (('batch_size',), 32), (('dataset', 'repo_id'), 'wrong')):
            actual = deepcopy(original); target = actual
            for key in path[:-1]: target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                trainer.compare_reference_config(actual, args)

    def test_fresh_public6d_metadata_only_before_factory(self):
        cfg, args = config_fixture(); actual = cfg.to_dict()
        actual['policy']['output_features']['action']['shape'] = [6]
        receipt = trainer.compare_reference_config(actual, args, allow_public_output=True)
        self.assertTrue(receipt['factory_action_feature_resolution_pending'])
        self.assertEqual(actual['policy']['output_features']['action']['shape'], [6])
        with self.assertRaises(ValueError): trainer.compare_reference_config(actual, args)
        actual['policy']['output_features']['action']['shape'] = [14]
        with self.assertRaises(ValueError): trainer.compare_reference_config(actual, args, allow_public_output=True)

    def test_real_fresh_cli_parse_without_model_or_gpu(self):
        from lerobot.configs import parser
        from lerobot.configs.train import TrainPipelineConfig
        @parser.wrap()
        def inspect(cfg: TrainPipelineConfig):
            cfg.validate()
            return cfg
        with tempfile.TemporaryDirectory(prefix="expanded1000-cli-") as name:
            _, args = config_fixture(Path(name))
            argv = ["cpu-config-check", f"--policy.path={trainer.PUBLIC_BASE}", "--policy.device=cuda", "--policy.push_to_hub=false",
                    "--policy.scheduler_decay_steps=150000", f"--dataset.repo_id={trainer.REPO_ID}",
                    f"--dataset.root={args.run / trainer.DATASET_REL}", "--rename_map=" + json.dumps(trainer.RENAME),
                    "--batch_size=16", "--steps=150000", "--save_freq=5000", "--log_freq=100", "--num_workers=4",
                    "--seed=1000", "--wandb.enable=false", f"--output_dir={args.output}"]
            with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=True):
                cfg = inspect()
            self.assertEqual(trainer.config_check(cfg, args)['status'], 'PASS')
            self.assertFalse(torch.cuda.is_initialized())

    def test_1000_composition_and_all_provenance_boundaries(self):
        with tempfile.TemporaryDirectory(prefix="expanded1000-data-") as name:
            manifest = dataset_fixture(Path(name))
            selected = trainer.dataset_boundaries(manifest)
            self.assertEqual(len(selected), 40)
            self.assertEqual(selected[0], 0); self.assertEqual(selected[-1], manifest['frames'] - 1)
            for mutation in ('missing_origin', 'bad_task_count', 'bad_ranges', 'old500'):
                bad = deepcopy(manifest)
                if mutation == 'missing_origin': bad['provenance'][50]['origin'] = 'retained_latest500'
                elif mutation == 'bad_task_count': bad['provenance'][99]['task'] = 'T2'
                elif mutation == 'bad_ranges': bad['task_frame_ranges']['T1'][0][1] += 1
                else: bad['episodes'] = 500
                with self.subTest(mutation=mutation), self.assertRaises(ValueError): trainer.dataset_boundaries(bad)

    def test_sampler_exact_resume_ignores_prefetched_rows(self):
        with tempfile.TemporaryDirectory(prefix="expanded1000-sampler-") as name:
            run = Path(name); manifest = dataset_fixture(run)
            sampler = sampler_from_dataset(run / trainer.DATASET_REL, total_samples=2400000, expected_frames=manifest['frames'])
            audit = ConsumedSampleAudit(sampler); stream = iter(sampler)
            for _ in range(7):
                batch = np.asarray([next(stream) for _ in range(16)])
                audit.validate_batch({'index': batch, 'task_index': sampler.task_indices[batch]}); audit.commit_batch()
            for _ in range(128): next(stream)
            state = audit.state_dict()
            resumed = sampler_from_dataset(run / trainer.DATASET_REL, start_sample=112, total_samples=2400000)
            self.assertEqual(ConsumedSampleAudit(resumed, state=state).state_dict(), state)
            self.assertTrue(np.array_equal(resumed.indices_at(112, 320), sampler.indices_at(112, 320)))
            self.assertEqual(resumed.counts_at(2400000).tolist(), [240000] * 10)
            bad = deepcopy(state); bad['task_sample_counts'][0] += 1
            with self.assertRaises(ValueError): ConsumedSampleAudit(resumed, state=bad)

    def test_checkpoint_hash_budget_and_resume_identity(self):
        with tempfile.TemporaryDirectory(prefix="expanded1000-checkpoint-") as name:
            run = Path(name); model, identity = checkpoint_fixture(run)
            # Identity tests do not pretend synthetic bytes are loadable tensors.
            with patch.object(trainer, 'saved_processors', return_value={}):
                self.assertEqual(trainer.verify_checkpoint(model, run, {}, 'official'), identity)
                for key, value in [('dataset_episodes', 500), ('additional_episodes', 499),
                                   ('schema', 'drawer-clearance-balanced-checkpoint-v1')]:
                    changed = dict(identity, **{key: value}); trainer.write(model / trainer.MODEL_MANIFEST, changed)
                    with self.subTest(key=key), self.assertRaises(ValueError): trainer.verify_checkpoint(model, run, {}, 'official')
                trainer.write(model / trainer.MODEL_MANIFEST, identity)
                (model / 'model.safetensors').write_bytes(b'tampered')
                with self.assertRaises(ValueError): trainer.verify_checkpoint(model, run, {}, 'official')
                (model / 'model.safetensors').write_bytes(b'synthetic CPU checkpoint identity; not model weights')
                cfg = trainer.read(model / 'train_config.json'); cfg['steps'] = 100000
                trainer.write(model / 'train_config.json', cfg)
                changed = dict(identity, training_config_sha256=trainer.sha(model / 'train_config.json'))
                trainer.write(model / trainer.MODEL_MANIFEST, changed)
                with self.assertRaises(ValueError): trainer.verify_checkpoint(model, run, {}, 'official')
            self.assertFalse(torch.cuda.is_initialized())

    def test_retirement_never_deletes_outside_owned_output(self):
        with tempfile.TemporaryDirectory(prefix="expanded1000-retirement-") as name:
            run = Path(name); output = run / 'train'; checkpoints = output / 'checkpoints'
            old = checkpoints / '005000'; latest = checkpoints / '010000'; outside = run / 'preserve'
            for path in (old, latest, outside): path.mkdir(parents=True)
            (old / 'keep').write_text('old'); (outside / 'keep').write_text('outside')
            (latest / 'pretrained_model').mkdir(); (latest / 'pretrained_model' / trainer.MODEL_MANIFEST).write_text('{}')
            (checkpoints / 'last').symlink_to(latest.name)
            record = dict(status='retiring', path=str(outside), replacement=str(latest), completed_steps=5000,
                          replacement_model_sha256='model', replacement_manifest_sha256=trainer.sha(latest / 'pretrained_model' / trainer.MODEL_MANIFEST))
            trainer.write(output / 'checkpoint_retention.json', {'retired': [], 'pending': record})
            with self.assertRaises(ValueError): trainer.recover_pending_retirement(output, run, {}, 'official')
            self.assertTrue((outside / 'keep').exists()); self.assertTrue((old / 'keep').exists())
            record['path'] = str(old); trainer.write(output / 'checkpoint_retention.json', {'retired': [], 'pending': record})
            with patch.object(trainer, 'verify_checkpoint', return_value={'completed_steps': 10000, 'model_sha256': 'model'}):
                self.assertTrue(trainer.recover_pending_retirement(output, run, {}, 'official'))
            self.assertFalse(old.exists()); self.assertTrue((outside / 'keep').exists())
            self.assertFalse(trainer.recover_pending_retirement(output, run, {}, 'official'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
