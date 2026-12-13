"""A coarse silhouette diagnostic specific to the five saved wave previews, at the waving hand."""
from pathlib import Path

import av
import numpy as np


def score(path, threshold):
    reference = intersection = union = 0
    count = 0
    with av.open(str(path)) as video:
        for frame in video.decode(video=0):
            image = frame.to_ndarray(format="rgb24")
            source, render, *_ = np.split(image, 5, axis=1)
            h, w = source.shape[:2]
            region = np.s_[round(h*.09):round(h*.24), round(w*.18):round(w*.38)]
            a, b = (tile[region].min(2) < threshold for tile in (source, render))
            if a.mean() < .03:
                continue
            count += 1
            reference += a.sum()
            intersection += (a & b).sum()
            union += (a | b).sum()
    if not count:
        raise ValueError(f"No raised-hand frames in {path}")
    return count, round(float(intersection / reference), 3), round(float(intersection / union), 3)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "viewer/public/anim"
    for path in sorted(root.glob("wave-*/preview.mp4")):
        print(path.parent.name, "frames, recall, IoU", {k: score(path, k) for k in (195, 215, 235)})
