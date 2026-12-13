"""CPU invariants for depth seeding and native velocity updates."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if not find_spec("torch"):
    raise unittest.SkipTest("Requires torch")

import numpy as np
import torch
from scene_flow import estimate, oriented, solve_motion
from surface import lift, midpoint, plan, texture_loss


class TestSurface(unittest.TestCase):
    def test_holdout(self):
        for row in plan(500):
            self.assertTrue(all(0 <= t < 121 and t % 6 for _, t in row))
            self.assertEqual(row[1], (row[0][0], row[0][1] + 1))

    def test_lift(self):
        k = torch.tensor([[50.0, 0, 5], [0, 50, 6], [0, 0, 1]])
        cam = torch.tensor([[0.0, 1, 0, 3], [-1, 0, 0, 4], [0, 0, 1, 5], [0, 0, 0, 1]])
        xyz = lift(torch.tensor([[10.0, 16.0]]), torch.tensor([[10.0]]), k, cam)
        torch.testing.assert_close(xyz, torch.tensor([[2.0, -2.0, 5.0]]))
        halfway = np.array(midpoint({"w2c": cam.tolist()}, {"w2c": np.eye(4)})["w2c"])
        self.assertAlmostEqual(np.linalg.det(halfway[:3, :3]), 1)

    def test_texture(self):
        image = torch.zeros(1, 3, 32, 32)
        image[:, :, 11:18, 10:15] = 1
        weights = torch.ones(1, 1, 32, 32)
        self.assertEqual(float(texture_loss(image, image, weights)), 0)
        self.assertGreater(float(texture_loss(0.5 * image, image, weights)), 0)
        self.assertLess(float(texture_loss(image + 0.2, image, weights)), 1e-5)

    def test_motion(self):
        rows = torch.eye(3)[None]
        rhs = torch.tensor([[1.0, 0.25, 0.2]])
        torch.testing.assert_close(
            solve_motion(rows, rhs, torch.ones_like(rhs)), rhs, rtol=0.02, atol=0.001
        )
        self.assertEqual(
            float(solve_motion(rows, rhs, torch.zeros_like(rhs)).norm()), 0
        )

    def test_flow(self):
        cam = SimpleNamespace(
            view=torch.eye(4),
            k=torch.tensor([[100.0, 0, 40], [0, 100, 40], [0, 0, 1]]),
            width=80,
            height=80,
        )
        fields = {0: torch.zeros((6, 4, 10, 10))}
        fields[0][:, 0] = -1
        fields[0][:, 2] = 1
        masks = {0: torch.ones(7, 1, 80, 80)}

        def infer():
            return estimate(
                torch.tensor([[0.0, 0.0, 10.0]]), 0, 1, [cam], fields, masks, 10
            )

        torch.testing.assert_close(
            infer(), torch.tensor([[1.0, 0.0, 0.0]]), atol=0.02, rtol=0
        )
        fields[0][0] = float("nan")  # the withheld t=0 may never be referenced
        self.assertTrue(torch.isfinite(infer()).all())
        fields[0][1, 0] = 4
        self.assertEqual(float(infer().norm()), 0)

    def test_six_camera_coverage(self):
        views = (0, 1, 11, 12, 13, 23)
        rows = list(plan(756, full=True, views=views))
        self.assertEqual({c for row in rows for c, t in row[:3]}, set(views))
        self.assertEqual({t for row in rows for c, t in row}, set(range(121)))

    @unittest.skipUnless(find_spec("fdanyone"), "Requires the pinned 4DAnyone checkout")
    def test_velocity(self):
        from fdanyone.reconstruction.gaussian import covariance4

        v = torch.tensor([[0.0, 0, 0], [-1, 2, 0.1], [0.4, -0.3, -0.4]])
        left, right, dt = oriented(v)
        cov, observed, var = covariance4(
            torch.full_like(v, 0.007).log(), dt, left, right
        )
        self.assertTrue((torch.linalg.eigvalsh(cov) > 0).all())
        torch.testing.assert_close(observed, v, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(var, torch.full_like(var, 0.056**2))


if __name__ == "__main__":
    unittest.main()
