"""Prepare compact local supervision for the Curls refinement ablation."""

import json
from pathlib import Path

import cv2
import numpy as np
from face_supervision import FEATURES, disagreement, regions

LAB = Path(__file__).resolve().parents[2] / "out/lab"
# Reference camera crops in native pixels. The face crop is rendered at 2x.
FACE = (208, 160, 320, 320)
MOTION = (112, 32, 512, 512)


def consensus(cameras, tracks):
    rows = []
    for i, xy in tracks.items():
        c = cameras[i]
        p = np.asarray(c["K"]) @ np.asarray(c["w2c"])[:3]
        rows.append(p[:2] - xy[..., None] * p[2])
    m = np.concatenate(rows, -2)
    xyz = np.linalg.pinv(m[..., :3]) @ -m[..., 3:]
    cam = cameras[0]
    p = np.asarray(cam["K"]) @ np.asarray(cam["w2c"])[:3]
    uv = p[:, :3] @ xyz + p[:, 3:]
    return uv[..., :2, 0] / uv[..., 2, 0, None]


def aligned_patches(src, source_xy, dest_xy, weights):
    # Align each feature separately to avoid stretching across the nose or jaw.
    # Keep source luminance only. Training consumes its spatial differences.
    result = []
    for ids, confidence in zip(FEATURES.values(), weights, strict=True):
        a = source_xy[ids]
        b = 2 * (dest_xy[ids] - FACE[:2])
        center = np.rint(b.mean(0)).astype(int)
        x, y = center - 80
        if x < 0 or y < 0 or x + 160 > FACE[2] * 2 or y + 160 > FACE[3] * 2:
            raise ValueError("Tracked feature outside face crop")
        # Use corner separation for scale so a blink does not stretch the eyelid.
        s = complex(*(b[1] - b[0])) / complex(*(a[1] - a[0]))
        R = np.array([[s.real, -s.imag], [s.imag, s.real]])
        T = b.mean(0) - [x, y] - R @ a.mean(0)
        patch = cv2.warpAffine(src, np.c_[R, T], (160, 160), flags=cv2.INTER_LINEAR)
        result.append((patch, (x, y, confidence)))
    return result


def motion_vectors(prev, curr, estimator):
    # 8x8 motion vectors, in current->previous pixel units. Reject occlusions
    # with a reverse prediction and large photometric mismatches.
    def blocks(a, b):
        field = estimator.calc(a, b, None)
        return cv2.resize(field, (64, 64), interpolation=cv2.INTER_AREA)

    back, fwd = blocks(curr, prev), blocks(prev, curr)
    return np.concatenate([back, fwd], axis=-1).astype(np.float16)


def build():
    cv2.setNumThreads(3)
    scene = json.loads((LAB.parent / "curls360-80000/scene.json").read_text())
    cams = scene["cameras"]
    tracks = {i: np.load(LAB / f"target-{i:02d}.npy")[:, :, :2] for i in (11, 0, 1)}
    coords = 0.65 * tracks[0] + 0.35 * consensus(cams, tracks)
    boxes = {
        i: regions(xy, disagreement(cams, tracks, i), 704, 1280)
        for i, xy in tracks.items()
    }
    frames = np.rint(np.array(scene["times"]) * 24).astype(int)
    source = np.load(LAB / "curls-speaks.npy")[:, :, :2]
    src = cv2.VideoCapture(str(LAB / "curls-speaks.mp4"))
    target = cv2.VideoCapture(str(LAB / "target-00.mp4"))
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    x, y, w, h = MOTION
    patches, positions, flow = [], [], []
    previous = None
    index = -1
    for t, frame in enumerate(frames):
        while index < frame:
            ok, raw = src.read()
            if not ok:
                raise ValueError("Missing source frame")
            index += 1
        ok, im = target.read()
        if not ok:
            raise ValueError("Missing generated frame")
        gray = cv2.cvtColor(im[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        if t:
            flow.append(motion_vectors(previous, gray, estimator))
        previous = gray
        refs = aligned_patches(
            cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY),
            source[frame],
            coords[t],
            [b[4] for b in boxes[0][t]],
        )
        patches.append([ref[0] for ref in refs])
        positions.append([ref[1] for ref in refs])
    src.release()
    target.release()
    np.savez_compressed(
        LAB / "refine-input.npz",
        patches=patches,
        positions=positions,
        flow=flow,
        face=FACE,
        motion=MOTION,
        **{f"cam{i}": v for i, v in boxes.items()},
    )
    print("Source patches", np.shape(patches), "motion grid", np.shape(flow))


if __name__ == "__main__":
    build()
