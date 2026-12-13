"""Audit generated camera agreement and prototype a local, same-view edge loss.

The diagnostic projects a landmark from two generated cameras into a third.
It measures consistency, including tracker error, not accuracy against reality.
"""
import json
from pathlib import Path

import numpy as np

FEATURES = {"left": [33, 133, 159, 145], "right": [362, 263, 386, 374], "mouth": [61, 291, 13, 14]}
ANCHORS = [1, 4, 5, 6, 10, 168, 197, 195, 50, 280, 101, 330, 205, 425, 117, 346]


def disagreement(cameras, tracks, held):
    """Pixel residuals for three synchronized tracks in original image coordinates."""
    if len(tracks) != 3 or held not in tracks:
        raise ValueError("Provide two fitting views and one test view")
    P = {i: np.array(cameras[i]["K"]) @ np.array(cameras[i]["w2c"])[:3] for i in tracks}
    equations = []
    for i, xy in tracks.items():
        if not np.isfinite(xy).all():
            raise ValueError(f"Missing landmarks in view {i}")
        if i != held:
            equations.append(P[i][:2] - xy[..., None] * P[i][2])
    rows = np.concatenate(equations, axis=-2)
    xyz = np.linalg.pinv(rows[..., :3]) @ -rows[..., 3:]
    uv = P[held][:, :3] @ xyz + P[held][:, 3:]
    if (uv[..., 2, 0] <= 0).any():
        raise ValueError("Landmarks behind camera")
    return uv[..., :2, 0] / uv[..., 2, 0, None] - tracks[held]


def regions(xy, delta, width, height):
    """Precompute (x, y, w, h, weight) per feature per frame on CPU."""
    result = []
    for pts, errors in zip(xy, delta, strict=True):
        frame = []
        for ids in FEATURES.values():
            p = pts[ids]
            span = np.linalg.norm(p[0] - p[1])
            if span < 8:
                continue
            size = np.rint([1.4 * span, span]).astype(int)
            x, y = np.rint(p.mean(0) - size / 2).astype(int)
            w, h = size
            if x < 0 or y < 0 or x + w > width or y + h > height:
                continue
            # A soft confidence, never a shift of the target pixels. Tune on held-out views.
            error = np.median(np.linalg.norm(errors[ids], axis=1))
            weight = 1 / (1 + (error / (0.1 * span)) ** 2)
            frame.append((x, y, w, h, float(weight)))
        result.append(frame)
    return result


def edge_loss(image, target, mask, boxes):
    """Auxiliary term for premultiplied BCHW images before random backgrounds.

    Pass one list of crops per batch item, [] for untracked views. A disagreement
    reduces that crop's contribution even when only one view in the batch is tracked.
    """
    if image.shape != target.shape or len(boxes) != len(image):
        raise ValueError("Mismatched images or batch of regions")
    total = image[0, 0, 0, 0] * 0
    for b, frame in enumerate(boxes):
        for x, y, w, h, weight in frame:
            sl = (b, slice(None), slice(y, y + h), slice(x, x + w))
            rgb = image[sl] - target[sl]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            valid = mask[sl][0] > 0.98
            for dim in (0, 1):
                pair = valid.narrow(dim, 0, valid.size(dim)-1) & valid.narrow(dim, 1, valid.size(dim)-1)
                total = total + weight * (lum.diff(dim=dim).abs() * pair).mean()
    return total / (2 * len(image) * len(FEATURES))


def audit(root):
    scene = json.loads((root / "curls360/scene.json").read_text())
    tracks = {i: np.load(root / f"lab/target-{i:02d}.npy")[:, :, :2] for i in (11, 0, 1)}
    for i, xy in tracks.items():
        camera = scene["cameras"][i]
        if len(xy) != len(scene["times"]):
            raise ValueError("Different track and scene lengths")
        delta = disagreement(scene["cameras"], tracks, i)
        aligned = delta - np.median(delta[:, ANCHORS], axis=1, keepdims=True)
        print(f"camera {i:02d}, median / p90 px, raw and translation-corrected")
        for name, ids in (("eyes", FEATURES["left"] + FEATURES["right"]), ("mouth", FEATURES["mouth"])):
            print(name, *(np.percentile(np.linalg.norm(d[:, ids], axis=2), [50, 90]).round(2)
                          for d in (delta, aligned)))
        boxes = regions(xy, delta, camera["width"], camera["height"])
        print("crops", sum(map(len, boxes)))
    return tracks


if __name__ == "__main__":
    audit(Path(__file__).resolve().parents[2] / "out")
