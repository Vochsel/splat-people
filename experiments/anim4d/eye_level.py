"""Estimate eye-level supervision from both camera rings for the Curls shot."""

import json

import cv2
import numpy as np
from between import maps
from face_anyone import triangulate
from prepare_refine import FACE, LAB
from prepare_surface import prepare

UPPER = (12, 13, 23)
LOWER = (0, 1, 11)
ANGLES = (-30, -15, 0, 15, 30)


def eye_camera(yaw, distance=1.15):
    rad = np.radians(yaw)
    s, c = np.sin(rad), np.cos(rad)
    center = np.array([0.007, 1.53, 0.132]) + distance * np.array([-s, 0, c])
    R = np.array([[c, 0, s], [0, -1.0, 0], [s, 0, -c]])
    view = np.eye(4)
    view[:3, :3] = R
    view[:3, 3] = -R @ center
    f = distance * 1550
    return {
        "K": [[f, 0.0, 160.0], [0.0, f, 160.0], [0.0, 0.0, 1.0]],
        "w2c": view.tolist(),
        "width": 320,
        "height": 320,
        "name": f"eye{yaw}",
    }


def main():
    cv2.setNumThreads(2)
    scene = json.loads((LAB.parent / "curls360-100000/scene.json").read_text())
    tracks = {}
    streams = {}
    aux = dict(np.load(LAB / "surface-input.npz"))
    for c in LOWER + UPPER:
        name = f"upper-orbit-{c}" if c in UPPER else f"target-{c:02d}"
        if c in UPPER:
            aux.update(prepare(c, upper=True))
        tracks[c] = np.load(LAB / f"{name}.npy")[:, :, :2] + (
            [112, 128] if c in UPPER else [0, 0]
        )
        streams[c] = cv2.VideoCapture(str(LAB / f"{name}.mp4"))
    np.savez_compressed(LAB / "six-input.npz", **aux)
    xyz = triangulate(scene, tracks) * scene["config"]["space_scale"]
    uv = {}
    results = {}
    for yaw in ANGLES:
        cam = eye_camera(yaw)
        p = np.array(cam["K"]) @ np.array(cam["w2c"])[:3]
        xy = xyz @ p[:, :3].T + p[:, 3]
        uv[yaw] = xy[:, :, :2] / xy[:, :, 2:]
        results[f"pose{yaw}"] = json.dumps(cam)
        results[f"guide{yaw}"] = []
    for t in range(len(xyz)):
        images = {}
        for c, stream in streams.items():
            ok, im = stream.read()
            if not ok:
                raise ValueError(t)
            images[c] = im
        for yaw in ANGLES:
            sides = [1 if yaw > 0 else 11] if yaw else []
            if abs(yaw) < 30:
                sides.append(0)
            cameras = [c + shift for c in sides for shift in (0, 12)]
            src = np.concatenate(
                [
                    tracks[c][t] - ([112, 128] if c in UPPER else [0, 0])
                    for c in cameras
                ],
                1,
            )
            grid, f = maps(uv[yaw][t], src, FACE[2])
            colors = np.stack(
                [
                    cv2.remap(
                        images[c],
                        grid[:, :, 2 * i : 2 * i + 2].copy(),
                        None,
                        cv2.INTER_LINEAR,
                    )[:, :, ::-1]
                    for i, c in enumerate(cameras)
                ]
            ).astype("f")
            # Midpoints are weak references. Exclude unsupported edges and
            # allow bright highlights to move with the observing direction.
            rgb = colors.mean(0)
            agreement = np.abs(colors - rgb).mean((0, 3))
            confidence = f / (1 + (agreement / 15) ** 2)
            rgb[f <= 0] = 0
            results[f"guide{yaw}"].append(
                np.dstack([rgb, confidence * 255]).round().astype(np.uint8)
            )
        if t % 30 == 0:
            print("Eye level", t, flush=True)
    for stream in streams.values():
        stream.release()
    np.savez_compressed(LAB / "eye-level.npz", **results)


if __name__ == "__main__":
    main()
