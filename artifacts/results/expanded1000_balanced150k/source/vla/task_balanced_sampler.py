"""Deterministic task-balanced frame stream, independent of DataLoader prefetch.

Each aligned block contains each task once, in shuffled order. Within a task,
frames are sampled uniformly with replacement, after episode-boundary exclusions.
The stream is indexed by consumed samples, not epochs or yielded/prefetched rows.
"""
from __future__ import annotations

from collections.abc import Iterator
import hashlib
from pathlib import Path

import numpy as np

SCHEMA = "task-balanced-frame-stream-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def int_array(values, name):
    a = np.asarray(values)
    require(a.ndim == 1 and a.dtype.kind in "iu" and len(a) > 0, f"{name} must be a nonempty integer vector")
    return a.astype(np.int64, copy=True)


class TaskBalancedFrameSampler:
    def __init__(self, task_indices, episode_from, episode_to, *, seed=1000,
                 start_sample=0, total_samples=1_600_000, drop_n_last_frames=0,
                 drop_n_first_frames=0, episode_indices_to_use=None, expected_tasks=10):
        self.task_indices = int_array(task_indices, "task_indices")
        starts = int_array(episode_from, "episode_from")
        ends = int_array(episode_to, "episode_to")
        require(len(starts) == len(ends) and starts[0] == 0 and ends[-1] == len(self.task_indices)
                and np.array_equal(starts[1:], ends[:-1]) and np.all(ends > starts), "Episode ranges must cover contiguous frame indices")
        for name, value in (("seed", seed), ("start_sample", start_sample), ("total_samples", total_samples),
                            ("drop_n_last_frames", drop_n_last_frames), ("drop_n_first_frames", drop_n_first_frames)):
            require(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"Invalid {name}")
        require(start_sample <= total_samples, "Sample cursor exceeds budget")
        self.seed, self.start_sample, self.total_samples = seed, start_sample, total_samples
        self.drop_n_last_frames, self.drop_n_first_frames = drop_n_last_frames, drop_n_first_frames
        if episode_indices_to_use is None:
            chosen = set(range(len(starts)))
        else:
            chosen_list = list(episode_indices_to_use)
            chosen = set(chosen_list)
            require(len(chosen) == len(chosen_list) and chosen and all(isinstance(v, int) and 0 <= v < len(starts) for v in chosen), "Invalid episode selection")
        valid = np.zeros(len(self.task_indices), dtype=bool)
        for episode, (begin, end) in enumerate(zip(starts, ends, strict=True)):
            require(len(np.unique(self.task_indices[begin:end])) == 1, "An episode contains more than one task")
            if episode in chosen:
                first, last = int(begin + drop_n_first_frames), int(end - drop_n_last_frames)
                if last > first:
                    valid[first:last] = True
        self.tasks = np.unique(self.task_indices)
        require(len(self.tasks) == expected_tasks and np.array_equal(self.tasks, np.arange(expected_tasks)), "Expected contiguous task IDs 0..N-1")
        self.pools = {int(task): np.flatnonzero(valid & (self.task_indices == task)).astype(np.int64) for task in self.tasks}
        require(all(len(pool) for pool in self.pools.values()), "Every task requires at least one eligible frame")
        self.n_tasks = len(self.tasks)
        self.eligible_mask = valid
        self.task_indices.flags.writeable = False
        digest = hashlib.sha256()
        for task, pool in self.pools.items():
            pool.flags.writeable = False
            digest.update(np.asarray([task, len(pool)], dtype="<i8").tobytes())
            digest.update(pool.astype("<i8", copy=False).tobytes())
        self.pool_sha256 = digest.hexdigest()

    def block(self, block_index):
        require(isinstance(block_index, int) and block_index >= 0, "Invalid block index")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, block_index])))
        order = rng.permutation(self.n_tasks)
        frames = np.asarray([self.pools[int(task)][rng.integers(len(self.pools[int(task)]))] for task in order], dtype=np.int64)
        return frames, order.astype(np.int64)

    def indices_at(self, start, count):
        require(isinstance(start, int) and isinstance(count, int) and start >= 0 and count >= 0 and start + count <= self.total_samples,
                "Requested sample range leaves configured stream")
        result = []
        position = start
        while position < start + count:
            frames, _ = self.block(position // self.n_tasks)
            offset = position % self.n_tasks
            take = min(self.n_tasks - offset, start + count - position)
            result.extend(frames[offset:offset + take])
            position += take
        return np.asarray(result, dtype=np.int64)

    def counts_at(self, consumed):
        require(isinstance(consumed, int) and 0 <= consumed <= self.total_samples, "Invalid consumed count")
        count = np.full(self.n_tasks, consumed // self.n_tasks, dtype=np.int64)
        remaining = consumed % self.n_tasks
        if remaining:
            _, tasks = self.block(consumed // self.n_tasks)
            count[tasks[:remaining]] += 1
        return count

    def __len__(self): return self.total_samples - self.start_sample

    def __iter__(self) -> Iterator[int]:
        position = self.start_sample
        while position < self.total_samples:
            frames, _ = self.block(position // self.n_tasks)
            offset = position % self.n_tasks
            take = min(self.n_tasks - offset, self.total_samples - position)
            for value in frames[offset:offset + take]:
                yield int(value)
            position += take

    def manifest(self):
        return dict(schema=SCHEMA, seed=self.seed, rng="numpy.PCG64(SeedSequence([seed, global_block_index]))",
                    numpy_version=np.__version__, task_block_size=self.n_tasks,
                    within_task="uniform eligible frames with replacement", total_samples=self.total_samples,
                    eligible_frame_counts={str(k): len(v) for k, v in self.pools.items()},
                    eligible_pool_sha256=self.pool_sha256, drop_n_first_frames=self.drop_n_first_frames,
                    drop_n_last_frames=self.drop_n_last_frames,
                    resume="start at checkpoint completed_updates * batch_size; prefetch does not advance consumed cursor")


def sampler_from_dataset(dataset_root, *, seed=1000, start_sample=0, total_samples=1_600_000,
                         drop_n_last_frames=0, expected_frames=None):
    """Read numeric index columns only; never decode or alter dataset media."""
    import pyarrow.dataset as pads
    root = Path(dataset_root)
    table = pads.dataset(root / "data", format="parquet").to_table(columns=["index", "task_index", "episode_index"])
    indices = np.asarray(table["index"]).astype(np.int64)
    order = np.argsort(indices)
    require(np.array_equal(indices[order], np.arange(len(indices))), "Dataset indices are not a complete contiguous view")
    if expected_frames is not None:
        require(len(indices) == expected_frames, "Dataset frame count differs from manifest")
    tasks = np.asarray(table["task_index"])[order]
    episodes = np.asarray(table["episode_index"])[order].astype(np.int64)
    metadata = pads.dataset(root / "meta/episodes", format="parquet").to_table(columns=["episode_index", "dataset_from_index", "dataset_to_index"])
    ep_order = np.argsort(np.asarray(metadata["episode_index"]))
    ep_ids = np.asarray(metadata["episode_index"])[ep_order]
    starts = np.asarray(metadata["dataset_from_index"])[ep_order]
    ends = np.asarray(metadata["dataset_to_index"])[ep_order]
    require(np.array_equal(ep_ids, np.arange(len(ep_ids))), "Episode metadata ordering differs")
    for ep, begin, end in zip(ep_ids, starts, ends, strict=True):
        require(np.all(episodes[int(begin):int(end)] == ep), "Frame episode IDs disagree with metadata")
    return TaskBalancedFrameSampler(tasks, starts, ends, seed=seed, start_sample=start_sample,
                                   total_samples=total_samples, drop_n_last_frames=drop_n_last_frames)


class ConsumedSampleAudit:
    """Verify actual model batches, committing counts only after optimizer success."""
    def __init__(self, sampler, batch_size=16, state=None):
        self.sampler = sampler
        self.batch_size = batch_size
        self.consumed = sampler.start_sample
        self.counts = sampler.counts_at(self.consumed)
        self.chain = "0" * 64
        if state is not None:
            require(state["schema"] == SCHEMA and state["sampler"] == sampler.manifest(), "Checkpoint sampler definition changed")
            require(state["consumed_samples"] == self.consumed and state["batch_size"] == batch_size, "Checkpoint sampler cursor changed")
            require(state["task_sample_counts"] == self.counts.tolist(), "Checkpoint task counts changed")
            require(len(state["actual_index_chain_sha256"]) == 64, "Invalid sampler digest")
            bytes.fromhex(state["actual_index_chain_sha256"])
            self.chain = state["actual_index_chain_sha256"]
        else:
            require(self.consumed == 0, "Resume requires a saved consumed-sample audit")
        self.pending = None

    def validate_batch(self, batch):
        require(self.pending is None, "Previous sampled batch has not been committed")
        def cpu_array(value):
            if hasattr(value, "detach"): value = value.detach().cpu().numpy()
            return np.asarray(value).reshape(-1)
        indices, tasks = cpu_array(batch["index"]), cpu_array(batch["task_index"])
        require(indices.dtype.kind in "iu" and tasks.dtype.kind in "iu", "Batch index/task IDs must be integral")
        require(len(indices) == len(tasks) == self.batch_size, "Unexpected training batch size")
        expected = self.sampler.indices_at(self.consumed, self.batch_size)
        require(np.array_equal(indices, expected), "Actual DataLoader order differs from balanced stream")
        require(np.array_equal(tasks, self.sampler.task_indices[expected]), "Actual task IDs differ from frame pools")
        self.pending = indices.astype("<i8").copy(), tasks.astype("<i8").copy()

    def commit_batch(self):
        require(self.pending is not None, "No verified model batch to commit")
        indices, tasks = self.pending
        self.counts += np.bincount(tasks, minlength=self.sampler.n_tasks)
        self.consumed += len(indices)
        require(np.array_equal(self.counts, self.sampler.counts_at(self.consumed)), "Consumed task counts violate block balance")
        self.chain = hashlib.sha256(bytes.fromhex(self.chain) + indices.tobytes() + tasks.tobytes()).hexdigest()
        self.pending = None

    def state_dict(self):
        require(self.pending is None, "Cannot checkpoint an uncommitted optimization batch")
        return dict(schema=SCHEMA, sampler=self.sampler.manifest(), batch_size=self.batch_size,
                    consumed_samples=self.consumed, task_sample_counts=self.counts.tolist(),
                    actual_index_chain_sha256=self.chain)


class AttributeProxy:
    """Override one upstream module attribute without altering global torch."""
    def __init__(self, original, **overrides): self._original, self._overrides = original, overrides
    def __getattr__(self, name): return self._overrides[name] if name in self._overrides else getattr(self._original, name)


def torch_with_balanced_loader(torch_module, dataset, sampler, batch_size=16, num_workers=4):
    """Return a proxy for lerobot_train.torch; Accelerate sees real torch classes."""
    def loader(actual_dataset, **kwargs):
        require(actual_dataset is dataset, "Unexpected dataset passed to balanced loader")
        require(kwargs.get("batch_size") == batch_size and kwargs.get("num_workers") == num_workers
                and kwargs.get("drop_last") is False, "Unexpected upstream DataLoader configuration")
        kwargs.update(sampler=sampler, shuffle=False,
                      generator=torch_module.Generator().manual_seed(sampler.seed))
        return torch_module.utils.data.DataLoader(actual_dataset, **kwargs)
    data = AttributeProxy(torch_module.utils.data, DataLoader=loader)
    return AttributeProxy(torch_module, utils=AttributeProxy(torch_module.utils, data=data))
