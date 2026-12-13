"""Local-only checks. No Modal functions are called."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if not find_spec("torch"):
    raise unittest.SkipTest("Requires torch")

import numpy as np
import torch

from face_supervision import disagreement, edge_loss
from modal_360 import fork_checkpoint


class TestContinuation(unittest.TestCase):
    def test_fork(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "100k.pt"
            child = Path(tmp) / "200k/latest.pt"
            config = dict(steps=100000, densify_until=50000, prune_until=100000)
            settings = dict(config, steps=200000)
            state = dict(step=98000, config=config, optimizer=torch.arange(4), rng=torch.get_rng_state())
            torch.save(state, parent)
            with self.assertRaises(ValueError):
                fork_checkpoint(parent, child, settings)
            self.assertFalse(child.exists())
            torch.save(dict(state, step=100000), parent)
            fork_checkpoint(parent, child, settings)
            result = torch.load(child, weights_only=True)
            self.assertEqual(result["config"], settings)
            self.assertEqual(torch.load(parent, weights_only=True)["config"], config)
            for name in ("rng", "optimizer"):
                self.assertTrue(torch.equal(result[name], state[name]))
            torch.save(dict(result, step=120000), child)
            fork_checkpoint(parent, child, settings)
            self.assertEqual(torch.load(child, weights_only=True)["step"], 120000)

    def test_held_camera(self):
        cameras, tracks = [], {}
        for i in range(3):
            view = np.eye(4)
            view[0, 3] = 1 - i
            cameras.append(dict(K=np.diag([300, 300, 1]), w2c=view))
            tracks[i] = np.array([[[100.0 * (1 - i), 50.0]]])
        tracks[1][..., 0] += 5
        np.testing.assert_allclose(disagreement(cameras, tracks, 1), [[[-5, 0]]], atol=1e-6)

    def test_edges(self):
        a = torch.zeros((1, 3, 16, 16), requires_grad=True)
        b = torch.zeros_like(a)
        mask = torch.ones_like(a[:, :1])
        boxes = [[(3, 3, 8, 8, 1.)]]
        self.assertEqual(edge_loss(a, b + 0.1, mask, boxes).item(), 0)
        b[:, :, 5, 5] = 1
        b[:, :, 13, 13] = 1
        self.assertEqual(edge_loss(a, b, mask, [[]]).item(), 0)
        self.assertEqual(edge_loss(a, b, mask * 0, boxes).item(), 0)
        loss = edge_loss(a, b, mask, boxes)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue((a.grad[:, :, 5, 5] < 0).all())
        self.assertEqual(a.grad[:, :, 13, 13].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
