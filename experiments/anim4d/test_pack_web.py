"""Small local fixtures for the 4D render-only export."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fetch_demo import verify
from pack_web import encode_sh, pack


class TestWebPack(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name)
        self.out = self.src / "web"
        self.meta = dict(
            format="4dgs-render/1", degree=3, count=4, directional=2,
            times=[0, 0.5, 1], config=dict(space_scale=0.1, near=0.2, far=20,
                                           marginal_threshold=0.05),
            source="private.npz", cameras=[{"name": "private"}], support="support.bin"
        )
        self.save()
        x = np.zeros((4, 20), "<f4")
        x[:, 7] = 0.1
        x[:, 11] = 1
        x[:, 0] = [-1.1, 0.3, 0.45, 1.05]
        x[:, 3] = [0, 0.5, 0.5, 1]
        x[:, 15] = [0, 1, -1, -1]
        x.tofile(self.src / "motion.bin")
        np.array([0, 255, 128, 255], "u1").tofile(self.src / "support.bin")
        sh = np.zeros((2, 16, 4), "<f2")
        sh[1, 0, 0] = -0.3
        sh.tofile(self.src / "sh.bin")

    def save(self):
        (self.src / "scene.json").write_text(json.dumps(self.meta))

    def raw(self, name):
        return gzip.decompress((self.out / (name + ".bin")).read_bytes())

    def test_compaction(self):
        result = pack(self.src, self.out)
        self.assertEqual((result["count"], result["directional"], result["fps"]), (3, 1, 2))
        self.assertFalse({"source", "cameras", "support"} & result.keys())
        raw = self.raw("motion")
        self.assertEqual(len(raw), 3 * 36)
        self.assertEqual(list(raw[-6:]), [255, 128, 255, 1, 0, 0])
        planes = np.frombuffer(raw[:24], "u1").reshape(8, 3).T.copy().view("<u2")
        xyz_t = result["minimum"] + planes * np.array(result["step"])
        np.testing.assert_allclose(xyz_t[:, 0], [0.3, 0.45, 1.05], atol=1e-5)
        sh = self.raw("sh")
        self.assertEqual(len(sh), 47)
        step = float(np.frombuffer(sh[:2], "<f2")[0])
        self.assertAlmostEqual(step * int.from_bytes(sh[2:3], signed=True), -0.3, places=3)

    def test_eyes_share_one_mask(self):
        meta = dict(views=[0, 1, 11, 12], frames=3, samples=4, sigma=0.0039)
        (self.src / "eyes.json").write_text(json.dumps(meta))
        eye = np.zeros((3, 12 + 19 * 4), "u1")
        eye[0, 36] = 180
        eye[1, 38] = 210
        eye[:, 40:43] = (121, 180, 40)
        eye.tofile(self.src / "eyes.bin")
        result = pack(self.src, self.out)
        self.assertEqual(result["eyes"]["count"], 2)
        raw = self.raw("eyes")
        self.assertEqual(len(raw), (12 + 2*19)*3)
        self.assertEqual(list(raw[24:26]), [180, 0])
        self.assertEqual(list(raw[74:76]), [0, 210])
        self.assertEqual([raw[26], raw[28], raw[30]], [197, 180, 116])

    def test_sh_block_boundary(self):
        rows = 32769
        x = np.zeros((rows, 16, 4), "<f2")
        x[-1, 14, 2] = 0.125
        data = b"".join(encode_sh(x, np.arange(rows)))
        self.assertEqual(len(data), 47 * rows)
        self.assertEqual(data[-1], 127)

    def test_face_range_follows_support_cull(self):
        self.meta["parentCount"] = 3
        self.save()
        self.assertEqual(pack(self.src, self.out)["faceStart"], 2)

    def test_bad_timeline(self):
        self.meta["times"] = [0, 0.7, 1]
        self.save()
        with self.assertRaisesRegex(ValueError, "evenly spaced"):
            pack(self.src, self.out)

    def test_protect_existing(self):
        pack(self.src, self.out)
        with self.assertRaises(FileExistsError):
            pack(self.src, self.out)
        with self.assertRaises(ValueError):
            verify(self.src / "sh.bin", "0" * 64)


if __name__ == "__main__":
    unittest.main()
