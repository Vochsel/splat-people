"""Measure expression retention from 24 fps Curls to a fixed, near-front 18 fps camera.

Run track_anyone.py on the source, generated target and native render first.
Apertures use interocular distance to avoid a false win from a closer crop.
"""
import argparse
from pathlib import Path

import numpy as np


def measures(points):
    def distance(i, j):
        return np.linalg.norm(points[:, i, :2] - points[:, j, :2], axis=-1)

    span = distance(33, 263)
    return {
        "lip_gap": distance(13, 14) / span,
        "lid_gap": (distance(159, 145) + distance(386, 374)) / (2 * span),
        "face_width_px": distance(234, 454),
    }


def compare(reference, candidate):
    a, b = measures(reference), measures(candidate)
    for name in a:
        valid = np.isfinite(a[name]) & np.isfinite(b[name])
        x, y = a[name][valid], b[name][valid]
        if len(y) < 3:
            print(name, "insufficient detections", len(y))
            continue
        corr = np.corrcoef(x, y)[0, 1] if min(x.std(), y.std()) > 0 else np.nan
        print(f"{name} n={len(y)} median={np.median(x):.3f}→{np.median(y):.3f} "
              f"std={x.std():.3f}→{y.std():.3f} correlation={corr:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    source = np.load(args.source)[np.rint(np.arange(121) * 24 / 18).astype(int)]
    previous = None
    for file in args.candidates:
        points = np.load(file)
        if points.shape != source.shape:
            raise ValueError(f"Track dimensions {points.shape}, expected {source.shape}")
        print(args.source.name, "→", file.name)
        compare(source, points)
        if previous is not None:
            print(previous.name, "→", file.name)
            compare(np.load(previous), points)
        previous = file
