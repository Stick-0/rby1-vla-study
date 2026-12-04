"""CPU checks for joint-delta semantics, physical normalization order and queues."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from joint_delta import DeltaChunkPolicy, absolute_to_delta, delta_to_absolute


class FakeBase:
    def __init__(self):
        self.config = SimpleNamespace(chunk_size=50, n_action_steps=50, n_obs_steps=1,
                                      adapt_to_pi_aloha=False, use_delta_joint_actions_aloha=False)
        self.calls = 0
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def eval(self):
        return self

    def predict_action_chunk(self, batch):
        self.calls += 1
        self.seen = batch["observation.state"].clone()
        result = torch.arange(50, dtype=torch.float32)[None, :, None].expand(len(self.seen), 50, 16).clone()
        result[..., 14] = -.5
        result[..., 15] = .75
        return result


def raw_batch(value=1., batch=1):
    state = torch.full((batch, 16), value)
    state[:, 14:] = torch.tensor([0., 1.])
    return {"observation.state": state, "task": ["test"] * batch}


class ConversionTests(unittest.TestCase):
    def test_numpy_roundtrip_and_grippers(self):
        anchor = np.arange(16, dtype=np.float32)
        actions = np.arange(50 * 16, dtype=np.float32).reshape(50, 16) / 100
        original = actions.copy()
        delta = absolute_to_delta(actions, anchor)
        np.testing.assert_allclose(delta_to_absolute(delta, anchor), original, atol=1e-6)
        np.testing.assert_array_equal(delta[:, 14:], actions[:, 14:])
        np.testing.assert_array_equal(actions, original)
        np.testing.assert_array_equal(anchor, np.arange(16, dtype=np.float32))

    def test_torch_batched_roundtrip(self):
        anchor = torch.arange(28, dtype=torch.float64).reshape(2, 14)
        absolute = torch.randn(2, 50, 16, dtype=torch.float64)
        delta = absolute_to_delta(absolute, anchor)
        torch.testing.assert_close(delta_to_absolute(delta, anchor), absolute)
        self.assertTrue(torch.equal(delta[..., 14:], absolute[..., 14:]))
        self.assertTrue(torch.equal(delta[:, 0, :14], absolute[:, 0, :14] - anchor))

    def test_episode_end_repetition_stays_repeated_not_zero(self):
        target = np.full((50, 16), 2., dtype=np.float64)
        q = np.full(16, .5, dtype=np.float64)
        delta = absolute_to_delta(target, q)
        self.assertTrue(np.all(delta[:, :14] == 1.5))
        np.testing.assert_array_equal(delta_to_absolute(delta, q), target)

    def test_anchor_is_measured_state_not_previous_target(self):
        actions = torch.full((50, 16), .4)
        measured = torch.full((16,), .1)
        previous_target = torch.full((16,), .3)
        self.assertFalse(torch.equal(absolute_to_delta(actions, measured),
                                     absolute_to_delta(actions, previous_target)))

    def test_reject_malformed_nonfinite_and_mixed_backend(self):
        good = np.zeros((50, 16), dtype=np.float32)
        anchor = np.zeros(16, dtype=np.float32)
        bad = [
            (good[:, :15], anchor), (good, anchor[:13]), (good, anchor[None]),
            (good[None].repeat(2, 0), anchor[None]), (good[:0], anchor),
            (good.astype(np.int64), anchor), (good, anchor.astype(np.float64)),
            (good + np.nan, anchor), (good, anchor + np.inf),
            (torch.zeros(50, 16), anchor), (good.tolist(), anchor),
        ]
        for action, q in bad:
            with self.subTest(shape=getattr(action, "shape", None)), self.assertRaises(ValueError):
                absolute_to_delta(action, q)


class QueueTests(unittest.TestCase):
    def adapter(self, pre=None, post=None):
        base = FakeBase()
        return base, DeltaChunkPolicy(base, pre or (lambda batch: batch), post or (lambda action: action))

    def test_changing_q_does_not_rebase_queued_actions(self):
        base, policy = self.adapter()
        first = policy.select_action(raw_batch(2.))
        self.assertTrue(torch.equal(first[:, :14], torch.full((1, 14), 2.)))
        for offset in range(1, 50):
            action = policy.select_action(raw_batch(100. + offset))
            self.assertTrue(torch.equal(action[:, :14], torch.full((1, 14), 2. + offset)))
            self.assertEqual(policy.last_delta["chunk_offset"], offset)
        self.assertEqual(base.calls, 1)
        self.assertTrue(policy.needs_replan())
        next_action = policy.select_action(raw_batch(7.))
        self.assertTrue(torch.equal(next_action[:, :14], torch.full((1, 14), 7.)))
        self.assertEqual((base.calls, policy.generation_count, policy.action_count), (2, 2, 51))
        self.assertEqual((policy.last_delta["chunk_index"], policy.last_delta["chunk_offset"]), (1, 0))

    def test_denormalize_before_add_and_raw_anchor_before_preprocessing(self):
        def pre(batch):
            # Deliberately mutates the supplied tensor: the anchor must already be cloned.
            batch["observation.state"].sub_(10.).div_(2.)
            return batch
        base, policy = self.adapter(pre, lambda prediction: prediction * 3. + 4.)
        action = policy.select_action(raw_batch(2.))
        self.assertTrue(torch.equal(action[:, :14], torch.full((1, 14), 6.)))
        self.assertTrue(torch.equal(base.seen[:, :14], torch.full((1, 14), -4.)))
        self.assertTrue(torch.equal(action[:, 14:], torch.tensor([[2.5, 6.25]])))
        self.assertTrue(torch.equal(policy.last_delta["chunk_anchor"], torch.full((1, 14), 2.)))

    def test_batched_anchors_and_grippers(self):
        _, policy = self.adapter()
        raw = raw_batch(1., batch=2)
        raw["observation.state"][1, :14] = 8.
        action = policy.select_action(raw)
        torch.testing.assert_close(action[:, 0], torch.tensor([1., 8.]))
        torch.testing.assert_close(action[:, 14:], torch.tensor([[-.5, .75], [-.5, .75]]))

    def test_reset_clears_anchor_queue_and_episode_counters(self):
        base, policy = self.adapter()
        policy.select_action(raw_batch(1.))
        policy.reset()
        self.assertEqual((policy.episode_action_count, policy.episode_generation_count), (0, 0))
        self.assertIsNone(policy.last_delta)
        action = policy.select_action(raw_batch(9.))
        self.assertTrue(torch.equal(action[:, :14], torch.full((1, 14), 9.)))
        self.assertEqual(policy.last_delta["chunk_index"], 0)
        self.assertEqual((policy.action_count, policy.generation_count), (2, 2))
        self.assertEqual(base.reset_calls, 2)

    def test_batch_change_rejected_without_advancing_queue(self):
        _, policy = self.adapter()
        policy.select_action(raw_batch())
        with self.assertRaises(ValueError):
            policy.select_action(raw_batch(batch=2))
        self.assertEqual(policy.action_count, 1)
        policy.select_action(raw_batch())
        self.assertEqual(policy.last_delta["chunk_offset"], 1)

    def test_result_mutation_does_not_change_remaining_queue(self):
        _, policy = self.adapter()
        action = policy.select_action(raw_batch(1.))
        with torch.inference_mode():
            action.fill_(999.)
        self.assertFalse(bool((policy.last_delta["absolute_target"] == 999.).any()))
        second = policy.select_action(raw_batch(42.))
        self.assertTrue(torch.equal(second[:, :14], torch.full((1, 14), 2.)))

    def test_full_chunk_does_not_execute_and_cannot_discard_queue(self):
        _, policy = self.adapter()
        self.assertEqual(tuple(policy.predict_action_chunk(raw_batch()).shape), (1, 50, 16))
        self.assertEqual((policy.generation_count, policy.action_count), (1, 0))
        policy.select_action(raw_batch())
        with self.assertRaises(ValueError):
            policy.predict_action_chunk(raw_batch())

    def test_invalid_protocol_and_raw_observations(self):
        base = FakeBase()
        base.config.n_action_steps = 10
        with self.assertRaises(ValueError):
            DeltaChunkPolicy(base, lambda x: x, lambda x: x)
        _, policy = self.adapter()
        for state in (torch.zeros(16), torch.zeros(1, 50, 16), torch.zeros(0, 16),
                      torch.ones(1, 16) * float("nan"), torch.full((1, 16), 2.)):
            with self.subTest(shape=state.shape), self.assertRaises(ValueError):
                policy.select_action({"observation.state": state})
        with self.assertRaises(ValueError):
            policy.select_action({})
        self.assertEqual(policy.generation_count, 0)

    def test_invalid_full_chunk_postprocessing_is_rejected(self):
        for post in (lambda x: x[:, 0], lambda x: x + float("inf")):
            _, policy = self.adapter(post=post)
            with self.assertRaises(ValueError):
                policy.select_action(raw_batch())
            self.assertEqual(policy.generation_count, 0)
            self.assertTrue(policy.needs_replan())


if __name__ == "__main__":
    unittest.main(verbosity=2)
