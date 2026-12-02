"""Offline checks: diagnostic capture must copy caches without mutating rollout state."""
import copy
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

SOURCE = Path('/home/jm/robot_sim/lightwheel_rby1_transfer/vla_lab/scripts/eval_diagnostics.py')
spec = importlib.util.spec_from_file_location('eval_diagnostics', SOURCE)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


class CachedSuccess:
    def __init__(self):
        self.task_id = 'T7'
        self.raw_predicate = False
        self.success_original = False
        self.ever_success = False
        self.context = NS(_success_flag=torch.tensor([True]), _success_cache=torch.tensor([17]),
                          _success_count=52, _start_success_check_count=10,
                          top_drawer_joint_name='top')
        self.env = NS(episode_length_buf=torch.tensor([100]))
        self.scene = NS(env_origins=torch.zeros((1, 3)))
        self.geometry = {'bowl': NS(half=np.array([.07, .07, .03]), center=np.array([0., 0., 0.]))}
        self.mapping = {'version': 'fake', 'geometry': {'bowl': {'size': [.14, .14, .06]}}}
        self.cached = {'predicate': False, 'success_original': False,
                       'articulations': {'drawer': {'joint_pos': torch.tensor([[0.06888857]])}},
                       'ee_frame': {'data': {'target_pos_w': np.array([[[.5, .1, 1.]]])}}}

    def snapshot(self):
        return self.cached

    def refresh(self):
        raise AssertionError('capture must not refresh')

    def update(self):
        raise AssertionError('capture must not update')


def frozen(success):
    errors = []
    return json.dumps(d._plain(vars(success), 'state', errors), sort_keys=True, allow_nan=False)


s = CachedSuccess()
before = frozen(s)
py_rng = random.getstate()
np_rng = copy.deepcopy(np.random.get_state())
torch_rng = torch.random.get_rng_state().clone()
r = d.capture_success(s, 101, 'post_update_pre_action')
m = d.capture_success_metadata(s)
assert not r['capture_errors'] and not m['capture_errors']
assert frozen(s) == before
assert random.getstate() == py_rng
assert np.random.get_state()[0] == np_rng[0]
assert np.array_equal(np.random.get_state()[1], np_rng[1])
assert np.random.get_state()[2:] == np_rng[2:]
assert torch.equal(torch.random.get_rng_state(), torch_rng)
assert r['cached_predicate_matches_snapshot'] is True
assert r['latch']['_success_cache'] == [17]
assert r['snapshot']['articulations']['drawer']['joint_pos'][0][0] == float(s.cached['articulations']['drawer']['joint_pos'][0, 0])
json.dumps(r, allow_nan=False)
json.dumps(m, allow_nan=False)
# Changing returned data must not affect any live cache, including nested lists.
r['snapshot']['articulations']['drawer']['joint_pos'][0][0] = 99
m['mapping']['geometry']['bowl']['size'][0] = 99
assert frozen(s) == before
post = d.capture_success(s, 101, 'post_action_refresh_only')
assert post['cached_predicate_matches_snapshot'] is False
assert 'stale_predicate_note' in post
assert frozen(s) == before
# Failure is explicit data, not a success/latch mutation or invalid JSON number.
s.snapshot = lambda: {'bad_value': float('nan')}
bad = d.capture_success(s, 101, 'post_update_pre_action')
assert bad['snapshot']['bad_value'] is None and bad['capture_errors']
json.dumps(bad, allow_nan=False)
def broken_snapshot():
    raise RuntimeError('test snapshot error')
s.snapshot = broken_snapshot
broken = d.capture_success(s, 101, 'post_update_pre_action')
assert broken['snapshot'] is None and 'test snapshot error' in broken['capture_errors'][0]['error']
assert broken['latch']['_success_cache'] == [17]
print(json.dumps({'status': 'PASS', 'checks': ['cached state unchanged', 'Python/NumPy/PyTorch RNG unchanged',
      'deep-copy isolation', 'no numeric rounding', 'strict JSON', 'post-action stale marker',
      'non-finite explicit error', 'snapshot exception explicit error']}, indent=2))
