"""Camera-local confidence and motion for the native facial refinement."""

import cv2
import numpy as np
from face_supervision import FEATURES
from prepare_refine import FACE, LAB, motion_vectors


def prepare(cam, upper=False):
    x, y, w, h = FACE
    name = f"upper-orbit-{cam}" if upper else f"target-{cam:02d}"
    if upper:
        x -= 112
        y -= 128
    points = np.load(LAB / f"{name}.npy")[:, :468, :2] - [x, y]
    if not np.isfinite(points).all():
        raise ValueError("Missing landmarks")
    movie = cv2.VideoCapture(str(LAB / f"{name}.mp4"))
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    masks, flows = [], []
    prev = None
    for t, pts in enumerate(points):
        ok, frame = movie.read()
        if not ok:
            raise ValueError(t)
        gray = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        if t:
            # motion_vectors is calibrated for a 512 px square. Retain its
            # eight pixel cells by padding outside this smaller crop.
            flows.append(
                motion_vectors(prev, padded(gray), estimator)[: h // 8, : w // 8]
            )
        prev = padded(gray)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(pts).astype("int32")), 64)
        for ids in FEATURES.values():
            center = np.rint(pts[ids].mean(0)).astype(int)
            span = np.linalg.norm(pts[ids[0]] - pts[ids[1]])
            cv2.ellipse(
                mask,
                tuple(center),
                tuple(np.rint([span * 0.74, span * 0.42]).astype(int)),
                0,
                0,
                360,
                255,
                -1,
            )
        masks.append(cv2.GaussianBlur(mask, (23, 23), 5))
    movie.release()
    print(cam, len(masks), flush=True)
    return {f"mask{cam}": np.stack(masks), f"flow{cam}": np.stack(flows)}


def padded(im):
    return cv2.copyMakeBorder(
        im, 0, 512 - im.shape[0], 0, 512 - im.shape[1], cv2.BORDER_REFLECT
    )


if __name__ == "__main__":
    cv2.setNumThreads(3)
    arrays = {}
    for cam in (0, 1, 11):
        arrays.update(prepare(cam))
    np.savez_compressed(LAB / "surface-input.npz", **arrays, face=FACE)
