"""Score the refinement forks against generated views at untrained refinement timestamps."""

import argparse
import json
import subprocess

import cv2
import numpy as np
from prepare_refine import FACE, LAB, MOTION


def evaluate(run, camera):
    movie = cv2.VideoCapture(str(LAB / f"{run}-view-{camera}.mp4"))
    reference = cv2.VideoCapture(str(LAB / f"target-{camera:02d}.mp4"))
    tracks = np.load(LAB / f"target-{camera:02d}.npy")
    aux = np.load(LAB / "refine-input.npz")
    x, y, w, h = FACE
    U, V, W, H = MOTION
    gy, gx = np.mgrid[:h, :w].astype("f")
    prev = None
    # Post-hoc check for improvements attributable to smoothing alone.
    # Evaluate a blend sweep on the control before motion compensation.
    blends = np.linspace(0, 1, 41, dtype="f")[:, None]
    prev_blur = None
    scores = {}

    def add(key, values):
        scores.setdefault(key, []).append(values)

    for t in range(121):
        ok, frame = movie.read()
        good, target = reference.read()
        if not (ok and good) or frame.shape != (640, 1920, 3):
            raise ValueError(f"Missing frame {t}")
        target = target[y : y + h, x : x + w]
        # Compare in the supervision camera's original pixel grid.
        panels = [
            cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            for im in np.hsplit(frame, 3)
        ]
        gray = np.stack(
            [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in [target, *panels]]
        ).astype("f")
        blur = cv2.GaussianBlur(gray[1], (7, 7), 1.0)
        if t % 6 == 0:
            mask = np.zeros((h, w), np.uint8)
            hull = cv2.convexHull(
                (tracks[t, :468, :2] - [x, y]).round().astype("int32")
            )
            cv2.fillConvexPoly(mask, hull, 1)
            inside = cv2.erode(mask, np.ones((15, 15), "uint8")).astype(bool)
            errors = gray[1:] - gray[0]
            face = errors[:, inside]
            add("face_mae", np.abs(face).mean(1))
            add("face_bias", face.mean(1))
            boxes = aux[f"cam{camera}"][t]
            for name, selected in [("eye", boxes[:2]), ("lip", boxes[2:])]:
                region = np.zeros_like(mask)
                for a, b, bw, bh, _ in selected.astype(int):
                    region[max(0, b - y) : b - y + bh, max(0, a - x) : a - x + bw] = 1
                region = inside & region.astype(bool)
                # Lower edge errors can also come from smoothing. Keep the
                # absolute edge strength of the target alongside each variant.
                add(
                    name + "_strength",
                    np.mean(
                        [
                            np.abs(np.diff(gray, axis=i, prepend=0))[:, region].mean(1)
                            for i in (1, 2)
                        ],
                        axis=0,
                    ),
                )
                if name == "eye":
                    strength = []
                    for axis in (0, 1):
                        a = np.diff(gray[1], axis=axis, prepend=0.0)[region]
                        b = np.diff(blur, axis=axis, prepend=0.0)[region]
                        strength.append(np.abs(a + blends * (b - a)).mean(1))
                    add("blur_strength", np.mean(strength, axis=0))
                add(name + "_mae", np.abs(errors[:, region]).mean(1))
                add(
                    name + "_edge",
                    np.mean(
                        [
                            np.abs(np.diff(errors, axis=i, prepend=0))[:, region].mean(
                                1
                            )
                            for i in (1, 2)
                        ],
                        axis=0,
                    ),
                )
            if t and camera == 0:
                flow = cv2.resize(aux["flow"][t - 1].astype("f"), (W, H))[
                    y - V : y - V + h, x - U : x - U + w
                ]
                u, v = gx + flow[:, :, 0], gy + flow[:, :, 1]
                predicted = np.stack(
                    [cv2.remap(im, u, v, cv2.INTER_LINEAR) for im in prev]
                )
                keep = inside & (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
                residual = gray - predicted
                add("motion_mae", np.abs(residual[1:] - residual[0])[:, keep].mean(1))
                residual_blur = blur - cv2.remap(prev_blur, u, v, cv2.INTER_LINEAR)
                delta = (residual_blur - residual[1])[keep]
                baseline = (residual[1] - residual[0])[keep]
                add("blur_motion", np.abs(baseline + blends * delta).mean(1))
                add("prediction_mae", np.abs(residual[:, keep]).mean(1))
                add("no_motion_mae", np.abs((gray - prev)[:, keep]).mean(1))
        prev = gray
        prev_blur = blur
    movie.release()
    reference.release()
    results = {
        k: np.round(np.mean(vals, axis=0).astype("float64"), 5).tolist()
        for k, vals in scores.items()
    }
    strength = np.array(results.pop("blur_strength"))
    if "motion_mae" in scores:
        idx = int(np.argmin(np.abs(strength - results["eye_strength"][3])))
        results["smoothed_control"] = {
            "blur_fraction": round(float(blends[idx, 0]), 3),
            "eye_strength": float(strength[idx]),
            "motion_mae": results.pop("blur_motion")[idx],
        }
        paired = np.array(scores["motion_mae"])
        results["motion_pairs"] = len(paired)
        results["motion_wins_against_a_b"] = (
            (paired[:, 2:] < paired[:, :2]).sum(axis=0).tolist()
        )
    return results


def export(run):
    # Synchronized three-up with real 4D renders. No enhancement or face layer.
    font = "/System/Library/Fonts/Helvetica.ttc"
    filters = ["pad=1920:720:0:80:color=0x16181b"]
    for i, label in enumerate(
        ["A   Control", "B   Detail", "C   Detail + motion prediction"]
    ):
        filters.append(
            f"drawtext=fontfile={font}:text='{label}':x={i * 640 + 24}:y=23:fontsize=30:fontcolor=white"
        )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-i",
            str(LAB / f"{run}-view-0.mp4"),
            "-i",
            str(LAB / f"{run}-view-1.mp4"),
            "-i",
            str(LAB / "curls-speaks.mp4"),
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0," + ",".join(filters) + "[v];"
            "[2:a]atrim=duration=6.722222,asetpts=PTS-STARTPTS,aloop=loop=1:size=400000[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            "-shortest",
            str(LAB / f"{run}-comparison.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    run = parser.parse_args().run
    results = {i: evaluate(run, i) for i in (0, 1)}
    print(json.dumps(results, indent=2), flush=True)
    (LAB / f"{run}-metrics.json").write_text(json.dumps(results, indent=2))
    if not (LAB / f"{run}-comparison.mp4").exists():
        export(run)
