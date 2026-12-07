"""Guided proxy: paint photoreal keyframes onto the 3D proxy before the recast.

The plain proxy has no eyes or mouth and a lumpy, glossy hair shell, so the video model invents
the face anew every frame (blinks, gaze following the camera, smile changes, moving highlights).
Here we:
  1. tile N proxy renders (known cameras) into one grid image
  2. one image edit turns the whole grid into photos of the person: a single generation, so the
     expression, eyes, lighting and hair agree across the views
  3. cut the grid up and register each cell to its proxy render (silhouette alignment)
  4. keyframes.json -> render_turntable.py --paint projects them onto the mesh (blended by angle)
The recast then follows a proxy that already has fixed eyes, mouth and hair strands.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

COLS, ROWS = 4, 2
CELL = (512, 912)  # 9:16, grid 2048 x 1824
VIEWS = [0, 18, 36, 54, 72, 90, 108, 126]  # of a 144-frame orbit: every 45 degrees from the front

GRID_PROMPT = (
    "Image 1 is a grid of 8 renders of one 3D figure seen from 8 camera angles around it. Image 2 "
    "is a photo of the real person. Redraw image 1 as the same grid of 8 photographs of the person "
    "in image 2, one per panel, at exactly the camera angle, framing, size, pose and silhouette of "
    "that panel. Keep the panel layout and borders exactly as they are. It is the same moment in "
    "every panel: identical facial expression as in image 2, eyes open looking straight ahead "
    "(in the direction the head faces, never toward the camera), same hair strands and parting, "
    "same clothing. Photorealistic, natural skin texture, sharp detailed hair. Plain light-grey "
    "studio backdrop, soft even diffuse lighting from all around, no shadows, no shiny highlights."
)


def make_grid(rdir: Path, out: Path, views=VIEWS) -> Path:
    W, H = CELL
    grid = Image.new("RGB", (W * COLS, H * ROWS), (220, 220, 222))
    for k, i in enumerate(views):
        im = Image.open(rdir / f"{i:04d}.png").convert("RGBA").resize((W, H), Image.LANCZOS)
        bg = Image.new("RGBA", im.size, (220, 220, 222, 255))
        grid.paste(Image.alpha_composite(bg, im).convert("RGB"), ((k % COLS) * W, (k // COLS) * H))
    grid.save(out)
    return out


def _silhouette(rgb: np.ndarray) -> np.ndarray:
    """Person mask of a photo on a plain backdrop: differs from the border colour."""
    border = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3),
                             rgb[:, :8].reshape(-1, 3), rgb[:, -8:].reshape(-1, 3)])
    bgc = np.median(border, 0)
    d = np.linalg.norm(rgb.astype(np.float32) - bgc, axis=2)
    m = (d > 18).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def split_grid(grid_img: Path, rdir: Path, out_dir: Path, views=VIEWS) -> list[dict]:
    """Cut the generated grid, align each cell to its proxy render, save at render resolution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = json.loads((rdir / "cameras.json").read_text())
    g = Image.open(grid_img).convert("RGB")
    cw, ch = g.width / COLS, g.height / ROWS
    keys = []
    for k, i in enumerate(views):
        x, y = (k % COLS) * cw, (k // COLS) * ch
        cell = g.crop((round(x), round(y), round(x + cw), round(y + ch))).resize((cams["w"], cams["h"]), Image.LANCZOS)
        cell = np.asarray(cell)
        proxy = np.asarray(Image.open(rdir / f"{i:04d}.png").convert("RGBA"))
        target = _silhouette(proxy[..., :3]).astype(np.float32)  # renders have an opaque backdrop
        src = _silhouette(cell).astype(np.float32)
        # similarity-ish (affine) alignment of the photo's silhouette onto the proxy's
        warp = np.eye(2, 3, dtype=np.float32)
        s = 0.25
        try:
            _, warp = cv2.findTransformECC(cv2.GaussianBlur(cv2.resize(target, None, fx=s, fy=s), (0, 0), 3),
                                           cv2.GaussianBlur(cv2.resize(src, None, fx=s, fy=s), (0, 0), 3),
                                           warp, cv2.MOTION_AFFINE,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
            warp[:, 2] /= s
        except cv2.error as e:
            print(f"  view {i}: alignment failed ({e}), using the cell as is")
        h, w = target.shape
        aligned = cv2.warpAffine(cell, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
        iou_before = (np.logical_and(src > 0, target > 0).sum() / max(1, np.logical_or(src > 0, target > 0).sum()))
        src_a = _silhouette(aligned) > 0
        iou_after = np.logical_and(src_a, target > 0).sum() / max(1, np.logical_or(src_a, target > 0).sum())
        path = out_dir / f"key_{i:04d}.png"
        Image.fromarray(aligned).save(path)
        # where the photo may be projected: inside its silhouette, away from the edge
        m = cv2.erode(src_a.astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
        Image.fromarray(m).save(out_dir / f"key_{i:04d}_mask.png")
        print(f"  view {i:3d}: silhouette IoU {iou_before:.3f} -> {iou_after:.3f}")
        keys.append({"image": str(path.resolve()), "c2w": cams["frames"][i]["c2w"], "fx": cams["fx"],
                     "fy": cams["fy"], "cx": cams["cx"], "cy": cams["cy"], "w": cams["w"], "h": cams["h"],
                     "iou": float(iou_after),
                     # the front view owns the whole face: a seam through the face looks awful,
                     # the views at 45/90 deg then only cover hair, ears and the sides
                     "bias": 0.45 if i == 0 else 0.0})
    (out_dir / "keyframes.json").write_text(json.dumps(keys, indent=1))
    return keys
