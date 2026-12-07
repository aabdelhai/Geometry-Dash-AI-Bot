import unittest

import numpy as np
import torch

import dqn_agent
from dqn_agent import DQNAgent

STATE = np.zeros((4, 84, 84), dtype=np.uint8)


def make_trained_agent():
    dqn_agent.LEARN_START = 50       # these are read when learn_step runs, so changing them here works
    dqn_agent.TRAIN_EVERY = 1
    dqn_agent.LR = 1e-3              # faster than normal so the test is short (read when the agent is created)
    agent = DQNAgent(buffer_size=100)
    for i in range(100):
        action = i % 2
        agent.remember(STATE, action, float(action), STATE, True)   # hold pays 1, release pays 0
    return agent


class TestLearning(unittest.TestCase):
    def setUp(self):
        self._saved = (dqn_agent.LEARN_START, dqn_agent.TRAIN_EVERY, dqn_agent.LR)

    def tearDown(self):
        dqn_agent.LEARN_START, dqn_agent.TRAIN_EVERY, dqn_agent.LR = self._saved

    def q_values(self, agent):
        with torch.no_grad():
            x = torch.as_tensor(STATE, device=agent.device).unsqueeze(0)
            return agent.policy(x)[0]

    def test_does_not_learn_until_buffer_has_enough(self):
        agent = DQNAgent(buffer_size=100)        # LEARN_START is 1000, and the buffer is empty
        for _ in range(20):
            agent.learn_step()
        self.assertIsNone(agent.last_loss)

    def test_steps_count_every_call(self):
        agent = DQNAgent(buffer_size=100)
        for _ in range(7):
            agent.learn_step()
        self.assertEqual(agent.steps, 7)

    def test_loss_goes_down(self):
        agent = make_trained_agent()
        agent.learn_step()
        first = agent.last_loss
        for _ in range(300):
            agent.learn_step()
        self.assertLess(agent.last_loss, first)

    def test_learns_that_hold_is_worth_more(self):
        agent = make_trained_agent()
        for _ in range(400):
            agent.learn_step()
        q = self.q_values(agent)
        print("Q(release), Q(hold) =", q.tolist())
        self.assertGreater(q[1].item(), q[0].item())
        self.assertGreater(q[1].item(), 0.5)     # should be heading toward 1.0
        self.assertLess(q[0].item(), 0.5)        # should be heading toward 0.0

    def test_weights_change_when_learning(self):
        agent = make_trained_agent()
        before = agent.policy.head[0].weight.clone()
        for _ in range(5):
            agent.learn_step()
        self.assertFalse(torch.equal(before, agent.policy.head[0].weight))

    def test_target_network_syncs(self):
        agent = make_trained_agent()
        agent.steps = dqn_agent.TARGET_SYNC - 1       # the next call hits the sync tick
        agent.learn_step()
        for p, t in zip(agent.policy.parameters(), agent.target.parameters()):
            self.assertTrue(torch.equal(p, t))


if __name__ == "__main__":
    unittest.main()