"""Visualize motion prediction on the generated camera, with optional 8x8 DCT sparsity measurement."""

import json
import subprocess

import cv2
import numpy as np
from prepare_refine import LAB, MOTION
from scipy.fft import dctn


def active_fraction(residual):
    # A simple quantization proxy. It excludes motion vectors, entropy coding
    # and other bitstream costs, so it cannot predict an encoded file size.
    blocks = residual.reshape(64, 8, 64, 8)
    coeff = dctn(blocks, axes=(1, 3), norm="ortho")
    return np.mean(np.abs(coeff) > 4)


def main():
    x, y, w, h = MOTION
    gy, gx = np.mgrid[:h, :w].astype("f")
    data = np.load(LAB / "refine-input.npz", allow_pickle=False)
    vectors = data["flow"].astype("f")
    target = cv2.VideoCapture(str(LAB / "target-00.mp4"))
    previous = None
    rows = []
    labels = ["Generated view", "Previous frame error", "Motion prediction error"]
    vf = ["pad=1536:580:0:68:color=0x151718"]
    for i, label in enumerate(labels):
        vf.append(
            f"drawtext=fontfile=/System/Library/Fonts/Helvetica.ttc:text='{label}':x={i * 512 + 20}:y=21:fontsize=25:fontcolor=white"
        )
    writer = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "1536x512",
            "-r",
            "18",
            "-i",
            "-",
            "-vf",
            ",".join(vf),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "13",
            "-movflags",
            "+faststart",
            str(LAB / "curls-prediction.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for t in range(len(vectors) + 1):
        ok, frame = target.read()
        if not ok:
            raise ValueError("Incomplete target")
        current = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY).astype(
            "f"
        )
        if t:
            off = cv2.resize(vectors[t - 1, :, :, :2], (w, h))
            warped = cv2.remap(
                previous,
                gx + off[:, :, 0],
                gy + off[:, :, 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            regular = current - previous
            compensated = current - warped
            rows.append(
                [
                    np.abs(regular).mean(),
                    np.abs(compensated).mean(),
                    active_fraction(regular),
                    active_fraction(compensated),
                ]
            )
            comparison = np.hstack(
                (current, 12 * np.abs(regular), 12 * np.abs(compensated))
            )
            writer.stdin.write(np.clip(comparison, 0, 255).astype("uint8").tobytes())
        previous = current
    writer.stdin.close()
    target.release()
    if writer.wait():
        raise RuntimeError("FFmpeg failed")
    scores = dict(
        zip(
            ("previous_mae", "predicted_mae", "previous_nonzero", "predicted_nonzero"),
            np.mean(rows, axis=0).tolist(),
            strict=True,
        )
    )
    print(scores)
    (LAB / "curls-prediction.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
