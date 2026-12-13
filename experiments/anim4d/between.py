"""Construct weak midpoint targets from two calibrated landmark tracks."""

import json

import cv2
import numpy as np
from face_anyone import triangulate
from prepare_refine import FACE, LAB
from scipy.spatial import Delaunay
from surface import midpoint


def maps(dest, src, size):
    tri = Delaunay(dest)
    # Compute barycentrics on a half-resolution grid. Interpolated
    # displacements suppress small triangle boundaries around eyelids.
    gy, gx = np.mgrid[:size:2, :size:2]
    grid = np.stack((gx.ravel(), gy.ravel()), 1) + 0.5
    idx = tri.find_simplex(grid)
    transform = tri.transform[idx]
    uv = np.einsum("nij,nj->ni", transform[:, :2], grid - transform[:, 2])
    weights = np.c_[uv, 1 - uv.sum(1)]
    samples = np.einsum("nk,nkd->nd", weights, src[tri.simplices[idx]])
    samples[idx < 0] = 0
    remap = cv2.resize(
        samples.reshape(size // 2, size // 2, src.shape[1]).astype("f"), (size, size)
    )
    inside = cv2.resize(
        (idx >= 0).astype("uint8").reshape(size // 2, size // 2),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )
    feather = np.clip((cv2.distanceTransform(inside, cv2.DIST_L2, 3) - 4) / 22, 0, 1)
    return remap, feather


def build():
    cv2.setNumThreads(2)
    scene = json.loads((LAB.parent / "curls360-100000/scene.json").read_text())
    cams = scene["cameras"]
    x, y, w, _ = FACE
    out = {}
    for side in (1, 11):
        pair = (0, side)
        tracks = {c: np.load(LAB / f"target-{c:02d}.npy")[:, :478, :2] for c in pair}
        streams = [cv2.VideoCapture(str(LAB / f"target-{c:02d}.mp4")) for c in pair]
        points = triangulate(scene, tracks) * scene["config"]["space_scale"]
        cam = midpoint(cams[0], cams[side])
        p = np.array(cam["K"]) @ np.array(cam["w2c"])[:3]
        uv = points @ p[:, :3].T + p[:, 3]
        dest = uv[:, :, :2] / uv[:, :, 2:] - [x, y]
        frames = []
        for t, pts in enumerate(dest):
            remap, feather = maps(
                pts, np.concatenate([tracks[c][t] for c in pair], 1), w
            )
            aligned = []
            for j, stream in enumerate(streams):
                ok, frame = stream.read()
                if not ok:
                    raise ValueError(t)
                aligned.append(
                    cv2.remap(
                        frame,
                        remap[:, :, 2 * j : 2 * j + 2].copy(),
                        None,
                        cv2.INTER_LINEAR,
                    ).astype("f")[:, :, ::-1]
                )
            a, b = aligned
            residual = np.abs(a - b).mean(2)
            # Reject large differences from occlusion, highlights or inconsistent motion.
            trust = feather / (1 + (residual / 26) ** 2)
            rgb = 0.54 * a + 0.46 * b
            rgb[feather <= 0] = 0
            frames.append(np.dstack([rgb, 255 * trust]).round().astype(np.uint8))
        for stream in streams:
            stream.release()
        out[f"guide{side}"] = np.stack(frames)
        print(side, len(frames), flush=True)
    np.savez_compressed(LAB / "between.npz", **out)


if __name__ == "__main__":
    build()
