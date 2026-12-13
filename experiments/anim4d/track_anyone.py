"""Landmarks for the Pexels 10331522 upper crop and 4DAnyone camera crops."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments/pipeline"))
from face import _detect

LAB = ROOT / "out/lab"


def detect(im):
    result = _detect(Image.fromarray(im[:, :, ::-1]))
    if not result.face_landmarks:
        return np.full((478, 3), np.nan)
    return np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]]) * [im.shape[1], im.shape[0], im.shape[1]]


def capture(movie):
    cap = cv2.VideoCapture(str(movie))
    tracks = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        tracks.append(detect(im))
    cap.release()
    return np.array(tracks)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        if path.endswith(".npz"):
            tracks = np.array([detect(rgb[:, :, ::-1]) for rgb in np.load(path)["rgb"]])
        else:
            tracks = capture(Path(path))
        print(path, len(tracks), "missed", np.isnan(tracks[:, 0, 0]).sum())
        print("eye centers", tracks[::30, [468, 473], :2].mean(1).round())
        np.save(Path(path).with_suffix(".npy"), tracks)
