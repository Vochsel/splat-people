# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["modal","numpy<2","numba==0.60.0","scipy","opencv-python-headless<4.12"]
# ///
"""Local controls for the facial detail pass. No Modal calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modal_splat as ms
import numpy as np
from face_registration import C0, displace, render


class PortraitTests(unittest.TestCase):
    def test_depth_crossing(self):
        data = np.zeros((2, 14), np.float32)
        data[:, 2] = [2, 1]
        data[:, 3:6] = (np.array([[1, 0, 0], [0, 0, 1]]) - 0.5) / C0
        data[:, 6] = 4
        data[:, 7:10] = -3
        data[:, 10] = 1
        intr = np.array([[40, 0, 4.5], [0, 40, 4.5], [0, 0, 1]])
        pixels = render(data, np.eye(3), np.zeros(3), intr, 9, 9)
        self.assertGreater(pixels[4, 4, 2], 0.97)
        self.assertLess(pixels[4, 4, 0], 0.03)
        self.assertEqual(pixels[4, 4, 4], 1)

    def test_motion_preserves_depth_and_hidden_points(self):
        intr = np.array([[40, 0, 4.5], [0, 40, 4.5], [0, 0, 1]])
        pts = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.5], [0.0, 0.0, -1.0]])
        flow = np.ones((9, 9, 2), "f") * [2, -1]
        change = displace(pts, np.eye(3), np.zeros(3), intr, np.ones((9, 9)), flow, 1.0)
        np.testing.assert_allclose(change[0], [0.05, -0.025, 0])
        np.testing.assert_array_equal(change[1:], np.zeros((2, 3)))

    def run_pipeline(self, fail=False, **kwargs):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ms, "VOL", Path(tmp)),
            patch.object(ms, "vol"),
            patch.object(ms, "splat_run") as train,
            patch.object(ms, "refine_portrait") as refine,
            patch.object(ms, "merge_tiles") as merge,
        ):
            train.map.return_value = [{}]
            merge.remote.return_value = {}
            refine.remote.return_value = {"sourcePSNR": [17.0, 24.0]}
            if fail:
                refine.remote.side_effect = ValueError("no source camera")
            spec = kwargs.pop("spec", None)
            ms.person.local("alex", spec, skip_orbits=True, **kwargs)
            status = json.loads((Path(tmp) / "alex/status.json").read_text())
            self.assertEqual(status["state"], "done")
            return status["portraitDetail"], refine.remote.call_args

    def test_merged_run_uses_body_camera(self):
        active, call = self.run_pipeline(spec={"base": "alex-body", "tiles": [{"name": "alex-body"}]})
        self.assertTrue(active)
        self.assertEqual(call.args, ("alex", "alex-body"))

    def test_no_refinement(self):
        for kwargs in [
            {"face_detail": False},
            {"sh_degree": 1},
            {"subject": "shoe"},
            {"orbit_model": "wan22-orbit"},
        ]:
            self.assertEqual(self.run_pipeline(**kwargs), (False, None))

    def test_no_stale_portrait_on_failure(self):
        active, call = self.run_pipeline(fail=True)
        self.assertFalse(active)
        self.assertEqual(call.args, ("alex", "alex"))


if __name__ == "__main__":
    unittest.main()
