"""CPU integration test. Put the patched 4DAnyone checkout on PYTHONPATH."""
import json
import tempfile
from fractions import Fraction
from importlib.util import find_spec
from unittest import SkipTest
from pathlib import Path

for dependency in ['torch', 'av', 'cv2', 'fdanyone']:
    if find_spec(dependency) is None:
        raise SkipTest(f"Requires {dependency}")

import cv2
import numpy as np
from fdanyone.model.vae import VaeExecutor
from fdanyone.reconstruction.data import TrainingData
from fdanyone.reconstruction.prepare import prepare


def test_transport():
    rng = np.random.default_rng(42)
    frames = tuple(rng.integers(0, 256, (64, 48, 3), dtype=np.uint8) for _ in range(4))

    class Decoded:
        def _decode_and_publish(self, latents, publish):
            return (publish(0, frames),)

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        result, masks = root / "source", root / "masks"
        (masks / "00").mkdir(parents=True)
        for i, frame in enumerate(frames):
            assert cv2.imwrite(str(masks / "00" / f"{i:06d}.png"), np.full(frame.shape[:2], 255, np.uint8))
        VaeExecutor.publish_targets(Decoded(), None, result, Fraction(25))
        camera = dict(camera_id=0, image_width=48, image_height=64, video="videos/00.mp4",
                      camera_to_world=np.eye(4).tolist(), K=[[80, 0, 24], [0, 80, 32], [0, 0, 1]])
        (result / "cameras.json").write_text(json.dumps(dict(camera_model="OPENCV", cameras=[camera])))
        metadata = dict(output=dict(fps="25", frames_per_video=len(frames), target_views=1))
        (result / "metadata.json").write_text(json.dumps(metadata))
        prepare(result, root / "data", masks=masks)
        dataset = TrainingData(root / "data")
        for index, expected in enumerate(frames):
            np.testing.assert_array_equal(dataset.pixels(index)[:3].transpose(1, 2, 0), expected)


if __name__ == "__main__":
    test_transport()
