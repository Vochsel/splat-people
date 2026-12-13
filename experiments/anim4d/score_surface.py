"""Compare native 4D close-ups with the generated orbit videos at matched times."""

import argparse
import json
import subprocess

import cv2
import numpy as np
from face_supervision import FEATURES
from prepare_refine import FACE, LAB


def metrics(run, c, all_frames=False):
    x, y, w, h = FACE
    upper = c in (12, 13, 23)
    if upper:
        x -= 112
        y -= 128
    aux = np.load(LAB / ("six-input.npz" if upper else "surface-input.npz"))
    name = f"upper-orbit-{c}" if upper else f"target-{c:02d}"
    masks, flows = aux[f"mask{c}"], aux[f"flow{c}"]
    tracks = np.load(LAB / f"{name}.npy")[:, :, :2] - [x, y]
    target = cv2.VideoCapture(str(LAB / f"{name}.mp4"))
    pair = cv2.VideoCapture(str(LAB / f"{run}-pair-{c}.mp4"))
    gy, gx = np.mgrid[:h, :w].astype("f")
    prev = None
    scores = {}
    for t in range(121):
        ok, a = target.read()
        good, b = pair.read()
        if not ok or not good or b.shape != (640, 1280, 3):
            raise ValueError(f"Missing frame {t}")
        panels = [a[y : y + h, x : x + w]] + [
            cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            for im in np.hsplit(b, 2)
        ]
        gray = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in panels]).astype(
            "f"
        )
        if all_frames or t % 6 == 0:
            face = masks[t] >= 60
            error = gray[1:] - gray[0]

            def add(key, vals):
                scores.setdefault(key, []).append(vals)

            add("face_mae", np.abs(error[:, face]).mean(1))
            add("face_bias", error[:, face].mean(1))
            for region, ids in [("eyes", ["left", "right"]), ("mouth", ["mouth"])]:
                mask = np.zeros((h, w), np.uint8)
                for k in ids:
                    pts = tracks[t, FEATURES[k]]
                    span = np.linalg.norm(pts[0] - pts[1])
                    cv2.ellipse(
                        mask,
                        tuple(np.rint(pts.mean(0)).astype(int)),
                        tuple(np.rint([span * 0.7, span * 0.46]).astype(int)),
                        0,
                        0,
                        360,
                        1,
                        -1,
                    )
                keep = mask.astype(bool) & face
                add(region + "_mae", np.abs(error[:, keep]).mean(1))
                g = np.concatenate(
                    [np.diff(gray, axis=i, prepend=0)[:, keep] for i in (1, 2)], 1
                )
                add(region + "_strength", np.abs(g).mean(1))
                normalized = g / np.maximum(
                    np.linalg.norm(g, axis=1, keepdims=True), 1e-8
                )
                add(region + "_gradient_cosine", normalized[1:] @ normalized[0])
            if t:
                flow = cv2.resize(flows[t - 1].astype("f"), (w, h))
                u, v = gx + flow[:, :, 0], gy + flow[:, :, 1]
                valid = face & (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
                residual = gray - np.stack(
                    [cv2.remap(im, u, v, cv2.INTER_LINEAR) for im in prev]
                )
                add(
                    "temporal_mae", np.abs(residual[1:] - residual[0])[:, valid].mean(1)
                )
        prev = gray
    target.release()
    pair.release()
    results = {
        k: np.mean(v, 0, dtype=float).round(5).tolist() for k, v in scores.items()
    }
    for k in ("face_mae", "eyes_mae", "temporal_mae"):
        vals = np.array(scores[k])
        results[k + "_wins"] = int((vals[:, 1] < vals[:, 0]).sum())
    return results


def compare(run):
    # Upsample the generated crops once, for display only.
    font = "/System/Library/Fonts/Helvetica.ttc"
    args = ["ffmpeg", "-v", "error", "-n"]
    filters = []
    for i, (c, label) in enumerate([(0, "Front"), (1, "30°"), (11, "−30°")]):
        args.extend(
            [
                "-i",
                str(LAB / f"target-{c:02d}.mp4"),
                "-i",
                str(LAB / f"{run}-pair-{c}.mp4"),
            ]
        )
        filters.extend(
            [
                f"[{2 * i}:v]crop=320:320:208:160,scale=640:640:flags=bicubic,setsar=1,format=gbrp,setpts=N/(18*TB)[ref{i}]",
                f"[{2 * i + 1}:v]setsar=1,format=gbrp,setpts=N/(18*TB)[pair{i}]",
                f"[ref{i}][pair{i}]hstack=inputs=2,pad=1920:720:0:80:color=0x121419,drawtext=fontfile={font}:text={label}:fontsize=24:x=500:y=26:fontcolor=0x98dfc3[view{i}]",
            ]
        )
    labels = ["Generated view", "100k splats", "Refined splats"]
    titles = ",".join(
        f"drawtext=fontfile={font}:text='{label}':fontsize=32:x={i * 640 + 22}:y=22:fontcolor=white"
        for i, label in enumerate(labels)
    )
    filters.append("[view0][view1][view2]concat=n=3:v=1:a=0," + titles + "[v]")
    filters.append(
        "[6:a]atrim=duration=6.722222,asetpts=PTS-STARTPTS,aloop=loop=2:size=400000[a]"
    )
    args.extend(
        [
            "-i",
            str(LAB / "curls-speaks.mp4"),
            "-filter_complex",
            ";".join(filters),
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
            "-shortest",
            "-movflags",
            "+faststart",
            str(LAB / f"{run}-comparison.mp4"),
        ]
    )
    subprocess.run(args, check=True)
    for camera, name in (
        (15, "midpoint"),
        ("sweep", "sweep"),
        ("free", "eye-level"),
        (12, "upper"),
    ):
        if (LAB / f"{run}-pair-{camera}.mp4").exists():
            export_pair(run, camera, name)


def export_pair(run, camera, name):
    font = "/System/Library/Fonts/Helvetica.ttc"
    labels = ["100k splats", "Refined splats"]
    title = ",".join(
        f"drawtext=fontfile={font}:text='{label}':fontsize=30:x={i * 640 + 22}:y=20:fontcolor=white"
        for i, label in enumerate(labels)
    )
    movie = LAB / f"{run}-pair-{camera}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-i",
            str(movie),
            "-i",
            str(LAB / "curls-speaks.mp4"),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            "pad=1280:720:0:80:color=0x121419," + title,
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            str(LAB / f"{run}-{name}.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--all-frames", action="store_true")
    args = parser.parse_args()
    cams = [0, 1, 11]
    if (LAB / f"{args.run}-pair-12.mp4").exists():
        cams.append(12)
    results = {c: metrics(args.run, c, args.all_frames) for c in cams}
    report = json.dumps(results, indent=2)
    scope = "-all" if args.all_frames else ""
    (LAB / f"{args.run}{scope}-metrics.json").write_text(report)
    print(report, flush=True)
    if not args.score_only:
        compare(args.run)
