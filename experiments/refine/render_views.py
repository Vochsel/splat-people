"""Render a trained splat from its own orbit cameras and from a virtual orbit around the head (runs on Modal, in the
gsplat image). Step 1 of the refine pass (see modal_splat.refine).

Everything comes from ONE 3D splat, so the views agree with each other by construction: nothing can drift between
them the way it does between separate generated videos. The renders are soft; a video restorer sharpens them next.

    python render_views.py --scene /vol/x/scene --ckpt /vol/x/gsplat2/ckpts/final.pt --out /vol/x/refine

Writes <out>/{body,head}.mp4 (renders over a flat grey, for the restorer), <out>/alpha/{body,head}_NNN.png and
<out>/cams.json (OpenCV world-to-camera + intrinsics per view, in the splat's own normalised coordinates).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/gsplat/examples")

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets.colmap import Parser  # noqa: E402
from gsplat.rendering import rasterization  # noqa: E402

dev = "cuda"
GREY = 0.8  # backdrop the renders are shown to the restorer on (as the repair pass did)


def look_at(pos, target, up):
    """OpenCV camera (x right, y down, z forward) at pos looking at target -> world-to-camera 4x4."""
    z = target - pos
    z /= np.linalg.norm(z)
    y = -(up - (up @ z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, z], 1)
    c2w[:3, 3] = pos
    return np.linalg.inv(c2w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-frac", type=float, default=0.30,
                    help="how much of the person's height the head view's frame height covers")
    ap.add_argument("--head-blur", type=float, default=0.5,
                    help="smallest footprint of a Gaussian in the head views, in BODY-frame pixels (sigma). The splat "
                         "was only ever trained at body-frame scale: closer in, its thin needle Gaussians show as "
                         "scratches, which the restorer then sharpens into hair-like lines everywhere. 0 = off")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "alpha").mkdir(parents=True, exist_ok=True)

    p = Parser(data_dir=a.scene, factor=1, normalize=True, test_every=100000)
    ck = torch.load(a.ckpt, map_location=dev)
    sp = {k: v.to(dev) for k, v in ck["splats"].items()}
    A, b = ck["col_A"].mean(0).to(dev), ck["col_b"].mean(0).to(dev)  # the average frame's colour
    W, H = p.imsize_dict[p.camera_ids[0]]
    K = p.Ks_dict[p.camera_ids[0]].astype(np.float64)

    c2w = p.camtoworlds
    cams = c2w[:, :3, 3]
    # up: normal of the orbit's camera circle, pointing the way the cameras' up does (as the crop script does)
    _, _, vt = np.linalg.svd(cams - cams.mean(0))
    up = vt[2] if vt[2] @ (-c2w[:, :3, 1].mean(0)) > 0 else -vt[2]
    pts, rgb = p.points, p.points_rgb.astype(np.float32)
    person = pts[rgb.sum(1) < 3 * 235]
    h = person @ up
    lo, hi = np.percentile(h, 1), np.percentile(h, 99)
    height = hi - lo
    head = (hi - 0.08 * height) * up  # height of the face
    top = person[h > hi - 0.13 * height].mean(0)
    axis = top - (top @ up) * up  # the vertical line through the head
    # same lens as the orbit; close enough in that the frame height covers head_frac of the person
    dist = (a.head_frac * height) * K[1, 1] / H  # the frame is H * d / fy world units tall at distance d
    # head views: from the SAME positions as the orbit cameras, turned towards the face with a longer lens.
    # Every head ray is then also a body ray from the same point, so nothing can hide in front of the face
    # (close-up cameras let the trainer fake the face with blobs near them: streaks and a doubled face)
    target = axis + (head @ up) * up
    d = np.linalg.norm(cams - target, axis=1).mean()
    Kh = K.copy()
    Kh[0, 0] = Kh[1, 1] = H * d / (a.head_frac * height)
    zoom = Kh[1, 1] / K[1, 1]
    views = [("body", i, np.linalg.inv(c2w[i]), K) for i in range(len(c2w))]
    for i in range(len(c2w)):
        cam_up = -c2w[i, :3, 1]
        views.append(("head", i, look_at(cams[i], target, cam_up), Kh))
    print(f"{len(c2w)} body views + {len(c2w)} head views at {W}x{H}; head lens {zoom:.2f}x the orbit's, "
          f"person height {height:.3f}")

    colors = torch.cat([sp["sh0"], sp["shN"]], 1)
    writers = {g: imageio.get_writer(out / f"{g}.mp4", fps=16, codec="libx264", macro_block_size=1,
                                     ffmpeg_params=["-crf", "4", "-pix_fmt", "yuv444p"]) for g in ("body", "head")}
    keep = rgb.sum(1) < 3 * 235
    step = max(1, int(keep.sum()) // 200000 + 1)
    meta = []
    with torch.no_grad():
        for g, k, w2c, Kv in views:
            vm = torch.from_numpy(w2c).float().to(dev)[None]
            Kt = torch.from_numpy(Kv).float().to(dev)[None]
            blur = g == "head" and a.head_blur > 0
            rc, ra, _ = rasterization(
                means=sp["means"], quats=sp["quats"], scales=torch.exp(sp["scales"]),
                opacities=torch.sigmoid(sp["opacities"]), colors=colors, viewmats=vm, Ks=Kt, width=W, height=H,
                sh_degree=0, packed=False,
                # antialiased: a dilated Gaussian keeps its total weight, so a needle fades instead of thickening
                rasterize_mode="antialiased" if blur else "classic",
                eps2d=(a.head_blur * zoom) ** 2 if blur else 0.3)
            rc, ra = rc[0] @ A.T + b * ra[0], ra[0]
            writers[g].append_data(((rc + GREY * (1 - ra)).clamp(0, 1) * 255).round().byte().cpu().numpy())
            imageio.imwrite(out / "alpha" / f"{g}_{k:03d}.png", (ra[..., 0].clamp(0, 1) * 255).round().byte().cpu().numpy())
            meta.append({"name": f"{g}_{k:03d}", "w2c": w2c.tolist(), "K": Kv.tolist()})
    for w in writers.values():
        w.close()
    (out / "cams.json").write_text(json.dumps({
        "W": W, "H": H, "K": K.tolist(), "views": meta,
        "points": pts[keep][::step].tolist(), "points_rgb": rgb[keep][::step].tolist()}))
    print(f"wrote {len(meta)} views -> {out}")


if __name__ == "__main__":
    main()
