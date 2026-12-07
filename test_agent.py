import unittest

import numpy as np
import torch

import dqn_agent
from dqn_agent import DQNAgent

OBS = np.zeros((4, 84, 84), dtype=np.uint8)


def make_agent():
    return DQNAgent(buffer_size=100)         # tiny buffer, so the test is light on memory


class TestEpsilon(unittest.TestCase):
    def test_starts_at_one(self):
        self.assertAlmostEqual(make_agent().epsilon(), dqn_agent.EPS_START)

    def test_halfway(self):
        agent = make_agent()
        agent.steps = dqn_agent.EPS_DECAY_STEPS // 2
        expected = (dqn_agent.EPS_START + dqn_agent.EPS_END) / 2
        self.assertAlmostEqual(agent.epsilon(), expected, places=3)

    def test_floor(self):
        agent = make_agent()
        agent.steps = dqn_agent.EPS_DECAY_STEPS * 10
        self.assertAlmostEqual(agent.epsilon(), dqn_agent.EPS_END)

    def test_never_increases(self):
        agent = make_agent()
        values = []
        for steps in range(0, dqn_agent.EPS_DECAY_STEPS * 2, 1000):
            agent.steps = steps
            values.append(agent.epsilon())
        self.assertEqual(values, sorted(values, reverse=True))


class TestAct(unittest.TestCase):
    def test_returns_zero_or_one(self):
        agent = make_agent()
        for _ in range(50):
            self.assertIn(agent.act(OBS), (0, 1))

    def test_greedy_follows_the_network(self):
        agent = make_agent()
        agent.epsilon = lambda: 0.0          # never explore
        with torch.no_grad():
            agent.policy.head[2].bias.copy_(torch.tensor([0.0, 100.0]))   # network loves "hold"
        self.assertTrue(all(agent.act(OBS) == 1 for _ in range(10)))
        with torch.no_grad():
            agent.policy.head[2].bias.copy_(torch.tensor([100.0, 0.0]))   # now it loves "release"
        self.assertTrue(all(agent.act(OBS) == 0 for _ in range(10)))

    def test_full_exploration_uses_both_actions(self):
        agent = make_agent()
        agent.epsilon = lambda: 1.0          # always explore
        actions = [agent.act(OBS) for _ in range(500)]
        self.assertIn(0, actions)
        self.assertIn(1, actions)

    def test_random_moves_are_sticky(self):
        agent = make_agent()
        actions = [agent._random_action() for _ in range(300)]
        changes = sum(1 for i in range(1, len(actions)) if actions[i] != actions[i - 1])
        self.assertLess(changes, 100)        # a coin flip every tick would give about 150

    def test_remember_fills_buffer(self):
        agent = make_agent()
        agent.remember(OBS, 1, 0.02, OBS, False)
        self.assertEqual(len(agent.buffer), 1)


if __name__ == "__main__":
    unittest.main()