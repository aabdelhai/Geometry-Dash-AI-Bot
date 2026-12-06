import unittest

import numpy as np

from dqn_agent import ReplayBuffer

SHAPE = (4, 84, 84)


def fake_state(value):
    return np.full(SHAPE, value, dtype=np.uint8)


class TestReplayBuffer(unittest.TestCase):
    def test_wraps_around_when_full(self):
        buf = ReplayBuffer(capacity=5)
        for i in range(8):
            buf.add(fake_state(i), 0, 0.0, fake_state(i), False)
        self.assertEqual(len(buf), 5)
        self.assertEqual(buf.ptr, 3)
        self.assertEqual(buf.states[0][0, 0, 0], 5)

    def test_sample_shapes(self):
        buf = ReplayBuffer(capacity=10)
        for i in range(10):
            buf.add(fake_state(i), i % 2, 0.1, fake_state(i), False)
        s, a, r, s2, d = buf.sample(4)
        self.assertEqual(s.shape, (4, 4, 84, 84))
        self.assertEqual(a.shape, (4,))

    def test_apply_death_rewinds_and_marks_terminal(self):
        buf = ReplayBuffer(capacity=20)
        for i in range(10):
            buf.add(fake_state(i), 0, 0.02, fake_state(i), False)
        buf.apply_death(lookback=4, penalty=-5.0)
        self.assertEqual(len(buf), 6)
        self.assertEqual(buf.rewards[5], -5.0)
        self.assertEqual(buf.dones[5], 1.0)
        buf.add(fake_state(99), 0, 0.02, fake_state(99), False)
        self.assertEqual(buf.states[6][0, 0, 0], 99)

    def test_apply_death_never_empties_the_buffer(self):
        buf = ReplayBuffer(capacity=10)
        for i in range(3):
            buf.add(fake_state(i), 0, 0.02, fake_state(i), False)
        buf.apply_death(lookback=50, penalty=-5.0)
        self.assertEqual(len(buf), 1)


if __name__ == "__main__":
    unittest.main()