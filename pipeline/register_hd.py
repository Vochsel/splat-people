# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy<2", "opencv-python-headless", "pillow", "rembg[cpu]"]
# ///
"""Register extra high-res views of the person (e.g. Nano Banana 3 side/back views) onto an orbit's cameras.

Each view is matched to the orbit frame it looks most like (silhouette + grey-level agreement after a scale/shift
fit), then refined with an ECC affine warp frame px -> view px. The trainer turns that into the view's camera:
K_view = A @ K_frame on frame's pose (same idea as the front-image anchor, generalised to any angle).

    uv run pipeline/register_hd.py <scene dir with images/ rgba/> <out dir> view1.png view2.png ...

Writes <out>/<view>.png (RGBA cut-out at --scale of the input) + <out>/<view>.json {frame, frame_to_view} and
<out>/check_<view>.jpg (view | matched frame) for eyeballing.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

p = argparse.ArgumentParser()
p.add_argument("scene")
p.add_argument("out")
p.add_argument("views", nargs="+")
p.add_argument("--scale", type=float, default=0.5, help="downscale the views first (3060x5440 is overkill)")
a = p.parse_args()
scene, out = Path(a.scene), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
session = new_session("birefnet-general")


def box(m):
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    return xs[0], xs[-1], ys[0], ys[-1]


frames = sorted((scene / "rgba").glob("*.png"))
fr = {f.stem: np.asarray(Image.open(f).convert("RGBA")) for f in frames}
print(f"{len(fr)} frames, {next(iter(fr.values())).shape[1::-1]}")

for vp in a.views:
    vp = Path(vp)
    name = vp.stem.replace("out-", "")
    img = Image.open(vp).convert("RGB")
    if a.scale != 1:
        img = img.resize((round(img.width * a.scale), round(img.height * a.scale)), Image.LANCZOS)
    cut = np.asarray(remove(img, session=session))
    vm = cut[..., 3] > 127
    vx0, vx1, vy0, vy1 = box(vm)
    vg = cv2.cvtColor(cut[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    cands = []
    for stem, f in fr.items():
        fm = f[..., 3] > 127
        fx0, fx1, fy0, fy1 = box(fm)
        k = (vy1 - vy0) / (fy1 - fy0)  # view px per frame px
        A = np.array([[k, 0, (vx0 + vx1) / 2 - k * (fx0 + fx1) / 2], [0, k, vy1 - k * fy1]], np.float32)
        # view resampled into the frame's pixels
        warped_m = cv2.warpAffine(vm.astype(np.uint8), A, fm.shape[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
        warped_g = cv2.warpAffine(vg, A, fm.shape[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_AREA)
        iou = (warped_m & fm).sum() / max((warped_m | fm).sum(), 1)
        both = warped_m & fm
        fg = cv2.cvtColor(f[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        x, y = warped_g[both], fg[both]
        ncc = float(np.corrcoef(x, y)[0, 1]) if both.sum() > 500 else 0.0
        cands.append((iou + 0.5 * ncc, stem, A, iou, ncc))
    cands.sort(key=lambda c: -c[0])
    # a side view and its mirror image have near-identical silhouettes: keep runners-up from other parts of the
    # orbit (8+ frames apart), so the trainer's pose refinement can tell them apart on the pixels
    nf, keep = len(fr), []
    for c in cands:
        if all(min(abs(int(c[1]) - int(k[1])), nf - abs(int(c[1]) - int(k[1]))) >= 8 for k in keep):
            keep.append(c)
    cands = keep
    score, stem, A, iou, ncc = cands[0]
    f = fr[stem]
    fg = cv2.cvtColor(f[..., :3], cv2.COLOR_RGB2GRAY)
    try:
        _, A = cv2.findTransformECC(fg, vg.astype(np.uint8), A, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6),
                                    vm.astype(np.uint8) * 255, 5)
        how = "ECC"
    except cv2.error as e:
        how = f"box only ({str(e)[:60]})"
    Image.fromarray(cut).save(out / f"{name}.png")
    (out / f"{name}.json").write_text(json.dumps({
        "frame": f"{stem}.jpg", "frame_to_view": A.tolist(), "iou": float(iou), "ncc": float(ncc),
        # runners-up (box fit only): the trainer refines the pose from each and keeps the best
        "candidates": [{"frame": f"{c[1]}.jpg", "frame_to_view": c[2].tolist()} for c in cands[1:4]]}))
    # check image: the frame warped into the view next to the view
    fw = cv2.warpAffine(f[..., :3], A, (cut.shape[1], cut.shape[0]))
    chk = np.concatenate([cut[..., :3], fw, (0.5 * cut[..., :3] + 0.5 * fw).astype(np.uint8)], 1)
    Image.fromarray(chk).resize((chk.shape[1] // 3, chk.shape[0] // 3)).save(out / f"check_{name}.jpg", quality=85)
    print(f"{name}: frame {stem} (iou {iou:.3f}, ncc {ncc:.3f}), {how}, k {np.linalg.norm(A[:, 0]):.2f}")
