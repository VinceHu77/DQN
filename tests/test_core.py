"""Unit tests for the three DQN core functions and replay preprocessing.

Run with:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from agent import Mario, pack_screen


class TestDQNCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        torch.manual_seed(0)
        cls.mario = Mario(
            state_dim=(4, 84, 84),
            action_dim=2,
            save_dir=Path(cls.tmpdir.name),
            gpu_id=None,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def setUp(self):
        torch.manual_seed(123)

    def test_td_estimate_selects_executed_action(self):
        state = torch.rand(5, 4, 84, 84)
        action = torch.tensor([1, 0, 1, 1, 0])
        estimate = self.mario.td_estimate(state, action)

        with torch.no_grad():
            all_q = self.mario.net(state, model="online")
        expected = all_q[torch.arange(5), action]
        torch.testing.assert_close(estimate, expected)
        self.assertEqual(estimate.shape, (5,))
        self.assertTrue(estimate.requires_grad)
        self.assertEqual(estimate.grad_fn is not None, True)

    def test_td_estimate_batch_of_one_keeps_batch_dim(self):
        state = torch.rand(1, 4, 84, 84)
        estimate = self.mario.td_estimate(state, torch.tensor([1]))
        self.assertEqual(estimate.shape, (1,))

    def test_td_target_terminal_mask_and_no_grad(self):
        reward = torch.tensor([1.0, 2.0, 3.0, 4.0])
        next_state = torch.rand(4, 4, 84, 84)
        done = torch.tensor([False, True, False, True])
        target = self.mario.td_target(reward, next_state, done)

        with torch.no_grad():
            bootstrap = self.mario.net(next_state, model="target").max(dim=1).values
        expected = torch.tensor([1.0, 2.0, 3.0, 4.0]) + self.mario.gamma * bootstrap
        expected[torch.tensor([1, 3])] = reward[torch.tensor([1, 3])]

        torch.testing.assert_close(target, expected, rtol=1e-5, atol=1e-6)
        self.assertFalse(target.requires_grad)

    def test_td_target_accepts_non_bool_done(self):
        reward = torch.tensor([1.0, 2.0])
        next_state = torch.rand(2, 4, 84, 84)
        target = self.mario.td_target(reward, next_state, torch.tensor([0, 1]))
        self.assertAlmostEqual(float(target[1]), 2.0, places=6)

    def test_double_dqn_uses_online_argmax_and_target_value(self):
        reward = torch.tensor([1.0, 2.0, 3.0])
        next_state = torch.rand(3, 4, 84, 84)
        done = torch.tensor([False, False, True])
        old = self.mario.double_dqn
        self.mario.double_dqn = True
        try:
            target = self.mario.td_target(reward, next_state, done)
        finally:
            self.mario.double_dqn = old
        with torch.no_grad():
            actions = self.mario.net(next_state, model="online").argmax(dim=1, keepdim=True)
            expected = reward + self.mario.gamma * self.mario.net(
                next_state, model="target"
            ).gather(1, actions).squeeze(1) * (~done)
        torch.testing.assert_close(target, expected, rtol=1e-5, atol=1e-6)

    def test_checkpoint_roundtrip_preserves_step_and_optimizer(self):
        self.mario.curr_step = 123
        self.mario.exploration_rate = 0.42
        path = self.mario.save("roundtrip.chkpt")
        loaded = Mario(
            state_dim=(4, 84, 84),
            action_dim=2,
            save_dir=self.mario.save_dir,
            checkpoint=path,
            gpu_id=None,
        )
        self.assertEqual(loaded.curr_step, 123)
        self.assertAlmostEqual(loaded.exploration_rate, 0.42, places=6)
        self.assertEqual(len(loaded.optimizer.state_dict()["param_groups"]), 1)

    def test_update_reports_loss_and_updates_parameters(self):
        state = torch.rand(3, 4, 84, 84)
        action = torch.tensor([0, 1, 0])
        estimate = self.mario.td_estimate(state, action)
        target = torch.tensor([1.0, 2.0, 3.0])
        expected_loss = float(self.mario.loss_fn(estimate, target))

        before = [p.detach().clone() for p in self.mario.net.online.parameters()]
        loss = self.mario.update_Q_online(estimate, target)
        after = [p.detach() for p in self.mario.net.online.parameters()]

        self.assertIsInstance(loss, float)
        self.assertAlmostEqual(loss, expected_loss, places=5)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, after)))

    def test_cache_roundtrip_uint8(self):
        state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        next_state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        self.mario.cache(state / 255.0, next_state / 255.0, 1, 2.5, False)
        cached_state, cached_next, action, reward, done = self.mario.memory[-1]
        self.assertEqual(cached_state.dtype, np.uint8)
        np.testing.assert_array_equal(cached_state, state)
        self.assertEqual(action, 1)
        self.assertEqual(reward, 2.5)
        self.assertFalse(done)

    def test_decode_frames_range_and_shape(self):
        frames = [np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8) for _ in range(2)]
        batch = self.mario.decode_frames(frames)
        self.assertEqual(tuple(batch.shape), (2, 4, 84, 84))
        self.assertEqual(batch.dtype, torch.float32)
        self.assertGreaterEqual(float(batch.min()), 0.0)
        self.assertLessEqual(float(batch.max()), 1.0)

    def test_pack_screen_recovers_bytes(self):
        frame = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        packed = pack_screen(frame)
        np.testing.assert_array_equal(packed, np.array([[[0, 128, 255]]], dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
