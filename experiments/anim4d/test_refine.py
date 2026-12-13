"""Local tests for motion compensation and fixed-checkpoint training arms."""

from importlib.util import find_spec
from unittest import SkipTest

if not find_spec("torch"):
    raise SkipTest("Requires torch")

import unittest

import numpy as np
import torch
from fast_training import PerceptualSubset
from refine import compensation, motion_error, patch_loss, sample_plan, zoom_camera


class RefineTests(unittest.TestCase):
    def test_plan(self):
        plan = sample_plan(768)
        self.assertEqual(plan, sample_plan(768))
        for ids, perm in plan:
            self.assertEqual(sorted(perm), list(range(4)))
            self.assertEqual(ids[1], ids[0] + 1)
            self.assertTrue(all(0 <= i < 121 * 24 and i % 121 % 6 != 0 for i in ids))

    def test_translation_and_blink(self):
        flow = torch.zeros(1, 4, 4, 4)
        flow[..., 0], flow[..., 2] = -2, 2
        grid, valid = compensation(flow, 32)
        # Exclude samples on the source border as well as out-of-frame pixels.
        self.assertEqual(int(valid.sum()), 29 * 30)
        truth = torch.zeros(2, 32, 32)
        truth[0, 6:15, 6:15] = 0.8
        truth[1, 6:15, 8:17] = 0.8
        truth[1, 9:11, 8:17] = 0.4
        self.assertEqual(float(motion_error(truth, truth, grid, valid[0])), 0)
        jitter = truth.clone()
        jitter[1] = jitter[1].roll(1, -1)
        jitter.requires_grad_(True)
        loss = motion_error(jitter, truth, grid, valid[0])
        loss.backward()
        self.assertGreater(float(loss.detach()), 0)
        self.assertTrue((jitter.grad.abs().sum((1, 2)) > 0).all())
        flow[..., 2] = 0
        _, valid = compensation(flow, 32)
        self.assertFalse(valid.any())

    def test_crop(self):
        cam = {"K": [[500, 0, 352], [0, 500, 640], [0, 0, 1]]}
        cropped = zoom_camera(cam, (208, 160, 320, 320))
        self.assertEqual(cropped["K"], [[1000, 0, 288], [0, 1000, 960], [0, 0, 1]])
        np.testing.assert_equal(cam["K"][0][0], 500)

    def test_source_gradients(self):
        image = torch.zeros(3, 200, 200, requires_grad=True)
        refs = torch.full((1, 160, 160), 0.22)
        positions = [(10, 10, 0.4)]
        self.assertEqual(float(patch_loss(image, refs, positions).detach()), 0)
        refs[0, 64] = 1
        patch_loss(image, refs, positions).backward()
        self.assertGreater(float(image.grad.abs().sum()), 0)
        self.assertEqual(float(image.grad[:, :10].abs().sum()), 0)

    def test_subset(self):
        net = PerceptualSubset(torch.nn.L1Loss(), 2)
        x = torch.arange(4, dtype=torch.float32)
        self.assertEqual(net(x, torch.zeros_like(x)), 0.5)


if __name__ == "__main__":
    unittest.main()
