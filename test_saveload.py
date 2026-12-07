import os
import tempfile
import unittest

import torch

from dqn_agent import DQNAgent


def make_agent():
    return DQNAgent(buffer_size=100)


class TestSaveLoad(unittest.TestCase):
    def test_round_trip_restores_weights_and_steps(self):
        a = make_agent()
        a.steps = 12345
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ck.pt")
            a.save(path)
            b = make_agent()                     # a fresh agent has different random weights
            self.assertFalse(torch.equal(a.policy.head[0].weight, b.policy.head[0].weight))
            b.load(path)
        self.assertTrue(torch.equal(a.policy.head[0].weight, b.policy.head[0].weight))
        self.assertTrue(torch.equal(a.target.head[2].bias, b.target.head[2].bias))
        self.assertEqual(b.steps, 12345)
        self.assertAlmostEqual(a.epsilon(), b.epsilon())

    def test_no_tmp_file_left_behind(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ck.pt")
            make_agent().save(path)
            self.assertEqual(os.listdir(folder), ["ck.pt"])

    def test_save_overwrites_existing(self):
        a = make_agent()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ck.pt")
            a.steps = 1
            a.save(path)
            a.steps = 2
            a.save(path)
            b = make_agent()
            b.load(path)
        self.assertEqual(b.steps, 2)

    def test_loaded_agent_behaves_the_same(self):
        import numpy as np
        a = make_agent()
        obs = np.zeros((4, 84, 84), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ck.pt")
            a.save(path)
            b = make_agent()
            b.load(path)
        with torch.no_grad():
            x = torch.as_tensor(obs, device=a.device).unsqueeze(0)
            self.assertTrue(torch.allclose(a.policy(x), b.policy(x)))


if __name__ == "__main__":
    unittest.main()