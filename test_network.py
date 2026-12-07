import unittest

import torch

from dqn_agent import QNetwork


class TestQNetwork(unittest.TestCase):
    def test_output_shape(self):
        net = QNetwork()
        batch = torch.zeros((5, 4, 84, 84), dtype=torch.uint8)
        out = net(batch)
        self.assertEqual(out.shape, (5, 2))

    def test_single_picture(self):
        net = QNetwork()
        one = torch.zeros((1, 4, 84, 84), dtype=torch.uint8)
        self.assertEqual(net(one).shape, (1, 2))

    def test_outputs_are_decimals(self):
        net = QNetwork()
        out = net(torch.zeros((2, 4, 84, 84), dtype=torch.uint8))
        self.assertTrue(out.dtype == torch.float32)

    def test_different_pictures_give_different_outputs(self):
        net = QNetwork()
        dark = torch.zeros((1, 4, 84, 84), dtype=torch.uint8)
        bright = torch.full((1, 4, 84, 84), 255, dtype=torch.uint8)
        self.assertFalse(torch.allclose(net(dark), net(bright)))

    def test_gradients_flow(self):
        net = QNetwork()
        out = net(torch.zeros((3, 4, 84, 84), dtype=torch.uint8))
        out.sum().backward()
        self.assertIsNotNone(net.conv[0].weight.grad)     # the first layer got a gradient


if __name__ == "__main__":
    unittest.main()