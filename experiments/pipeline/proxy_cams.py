"""Exact cameras for the proxy route (replaces VGGT pose estimation).

The recast videos are video-to-video restyles of the Blender orbits, so their frames line up with
the proxy renders, and the Blender cameras (proxy_render*/cameras.json) are the true cameras.

build_sparse() writes a COLMAP binary model (cameras/images/points3D.bin) with:
  - one PINHOLE camera per pass (body, head), scaled to the recast frame size
  - initial points sampled on the Rodin mesh, coloured from the frame that faces them most directly
  - optional per-image visibility tracks, which turn on gsplat's built-in depth loss
    (each image is supervised with the depth of the mesh points it can see)

With both a body and a head pass it also returns what keeps the two consistent:
  - ignore masks: the head region of every body frame, so only the head pass trains the head
    (the two recasts never agree exactly on the face, and the splat would blur between them)
  - a colour correction (gain, offset per channel) that maps the head pass onto the body pass,
    fitted on mesh points both passes see, so the neck / hair seam doesn't show
"""

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter

GLTF_TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)  # Y-up -> Z-up


def rotmat_to_qvec(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def pick_frames(n_pick: int, n_video: int, n_render: int):
    """Evenly spaced picks over a closed 360 loop -> (video frame idx, render frame idx)."""
    vid = (np.arange(n_pick) * n_video / n_pick).round().astype(int) % n_video
    ren = (vid * n_render / n_video).round().astype(int) % n_render
    return vid, ren


def visible(pts, nrm, w2c, K, W, H, cell=6, tol=0.015):
    """Point z-buffer: a point is visible if it faces the camera and is within tol of the
    nearest point in its screen cell. tol is in scene units (scaled by caller)."""
    pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    view = -(pc / np.linalg.norm(pc, axis=1, keepdims=True))
    facing = (view * (nrm @ w2c[:3, :3].T)).sum(1) > 0.05
    ok = facing & (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    cu, cv = (u // cell).astype(int), (v // cell).astype(int)
    key = np.where(ok, cv * (W // cell + 1) + cu, -1)
    zbuf = np.full(key.max() + 2, np.inf)
    np.minimum.at(zbuf, key[ok], z[ok])
    return ok & (z <= zbuf[np.maximum(key, 0)] + tol)


def build_sparse(out: Path, passes: list[dict], n_points: int = 150_000, depth: bool = True,
                 depth_points: int = 8000):
    """passes: [{"prefix": "body", "cams": cameras.json path, "frames": dir of picked frames
    named <prefix>_0000.png..., "render_idx": [render frame per picked frame]}]"""
    mesh = trimesh.load(out / "proxy.glb", force="mesh")
    pts, face = trimesh.sample.sample_surface(mesh, n_points)
    pts = pts @ GLTF_TO_BLENDER.T
    nrm = mesh.face_normals[face] @ GLTF_TO_BLENDER.T
    height = pts[:, 2].max() - pts[:, 2].min()

    cameras, images, ridx = [], [], []  # (cam_id, W, H, fx, fy, cx, cy), (name, cam_id, w2c, path)
    for cam_id, ps in enumerate(passes, start=1):
        cams = json.loads(Path(ps["cams"]).read_text())
        frames = sorted(Path(ps["frames"]).glob(f"{ps['prefix']}_*.png"))
        W, H = Image.open(frames[0]).size
        sx, sy = W / cams["w"], H / cams["h"]  # recast frames are a slightly different size
        cameras.append((cam_id, W, H, cams["fx"] * sx, cams["fy"] * sy, cams["cx"] * sx, cams["cy"] * sy))
        for f, r in zip(frames, ps["render_idx"]):
            images.append((f.name, cam_id, np.linalg.inv(np.array(cams["frames"][r]["c2w"])), f))
            ridx.append(int(r))

    def K_of(cam_id):
        _, W, H, fx, fy, cx, cy = cameras[cam_id - 1]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), W, H

    # colour: from the body view facing each point most directly
    body = [im for im in images if im[1] == 1]
    centers = np.array([np.linalg.inv(im[2])[:3, 3] for im in body])
    dirs = centers[None] - pts[:, None]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    best = np.argmax((dirs * nrm[:, None]).sum(-1), axis=1)
    rgb = np.full((len(pts), 3), 160, np.uint8)
    K, W, H = K_of(1)
    for k in np.unique(best):
        sel = np.where(best == k)[0]
        img = np.asarray(Image.open(body[k][3]).convert("RGB"))
        pc = pts[sel] @ body[k][2][:3, :3].T + body[k][2][:3, 3]
        u = np.clip((K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int), 0, W - 1)
        v = np.clip((K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int), 0, H - 1)
        rgb[sel] = img[v, u]

    # visibility tracks (point -> images that see it) for the depth loss
    # (capped per image: gsplat's pure-python COLMAP reader is slow on millions of links)
    tracks = [[] for _ in pts]
    rng = np.random.default_rng(0)
    if depth:
        for img_id, (_, cam_id, w2c, _) in enumerate(images, start=1):
            K, W, H = K_of(cam_id)
            vis = np.where(visible(pts, nrm, w2c, K, W, H, tol=0.015 * height))[0]
            for p in rng.choice(vis, min(len(vis), depth_points), replace=False):
                tracks[p].append(img_id)

    sparse = out / "sparse"
    sparse.mkdir(exist_ok=True)
    with open(sparse / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cam_id, W, H, fx, fy, cx, cy in cameras:
            f.write(struct.pack("<iiQQ4d", cam_id, 1, W, H, fx, fy, cx, cy))  # model 1 = PINHOLE
    with open(sparse / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for img_id, (name, cam_id, w2c, _) in enumerate(images, start=1):
            f.write(struct.pack("<I4d3dI", img_id, *rotmat_to_qvec(w2c[:3, :3]), *w2c[:3, 3], cam_id))
            f.write(name.encode() + b"\0")
            f.write(struct.pack("<Q", 0))
    with open(sparse / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for i, (pt, c, tr) in enumerate(zip(pts, rgb, tracks)):
            f.write(struct.pack("<Q3d3BdQ", i + 1, *pt, *c, 0.0, len(tr)))
            if tr:
                f.write(np.array([(t, 0) for t in tr], dtype="<u4").tobytes())

    # sanity overlays: mesh points projected onto the first frame of each pass
    for cam_id, ps in enumerate(passes, start=1):
        name, _, w2c, path = next(im for im in images if im[1] == cam_id)
        K, W, H = K_of(cam_id)
        img = np.asarray(Image.open(path).convert("RGB")).copy()
        vis = visible(pts, nrm, w2c, K, W, H, tol=0.015 * height)
        pc = pts[vis] @ w2c[:3, :3].T + w2c[:3, 3]
        u = (K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
        v = (K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
        img[v, u] = (0, 255, 0)
        Image.fromarray(img).save(out / f"check_{ps['prefix']}.png")

    n_tr = sum(len(t) for t in tracks)
    print(f"sparse: {len(cameras)} cameras, {len(images)} images, {len(pts)} mesh points, "
          f"{n_tr} visibility links ({n_tr / max(1, len(images)):.0f} depth points per image)")

    prefixes = [ps["prefix"] for ps in passes]
    colour = {}
    if prefixes[0] == "body" and "head" in prefixes:
        hid = prefixes.index("head") + 1
        Kh, Wh, Hh = K_of(hid)
        Kb, Wb, Hb = K_of(1)
        tol = 0.015 * height
        head_ims = [i for i, im in enumerate(images) if im[1] == hid]
        body_ims = [i for i, im in enumerate(images) if im[1] == 1]
        vis_h = {i: visible(pts, nrm, images[i][2], Kh, Wh, Hh, tol=tol) for i in head_ims}
        cover = sum(vis_h.values())

        # 1. ignore masks: head + neck points the head orbit sees well, projected into body frames
        own = (cover >= 3) & (pts[:, 2] > pts[:, 2].max() - 0.2 * height)
        ign = out / "ignore"
        shutil.rmtree(ign, ignore_errors=True)
        ign.mkdir()
        r = max(2, int(Hb / 400))
        for k, i in enumerate(body_ims):
            name, _, w2c, path = images[i]
            pc = pts[own] @ w2c[:3, :3].T + w2c[:3, 3]
            u, v = Kb[0, 0] * pc[:, 0] / pc[:, 2] + Kb[0, 2], Kb[1, 1] * pc[:, 1] / pc[:, 2] + Kb[1, 2]
            m = Image.new("L", (Wb, Hb), 0)
            d = ImageDraw.Draw(m)
            for x, y in zip(u, v):
                d.rectangle((x - r, y - r, x + r, y + r), fill=255)
            m = m.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(5))
            m.save(ign / name)
            if k == 0:
                img = Image.open(path).convert("RGB")
                Image.composite(Image.new("RGB", img.size, (255, 0, 0)), img,
                                m.point(lambda a: a // 2)).save(out / "check_ignore.png")

        # 2. colour: same-angle head and body frames, colours of the mesh points both see
        ridx_a = np.array(ridx)
        xs, ys = [], []
        for i in head_ims[::4]:
            j = body_ims[int(np.argmin(np.abs(ridx_a[body_ims] - ridx[i])))]
            both = vis_h[i] & visible(pts, nrm, images[j][2], Kb, Wb, Hb, tol=tol)
            # blur both to the same physical scale: the head frame is a ~4x closer view
            zh = (pts[both] @ images[i][2][2, :3] + images[i][2][2, 3])
            zb = (pts[both] @ images[j][2][2, :3] + images[j][2][2, 3])
            zoom = float(np.median((Kh[0, 0] / zh) / (Kb[0, 0] / zb)))
            cols = []
            for idx, (K, W, H), blur in ((i, (Kh, Wh, Hh), 6 * zoom), (j, (Kb, Wb, Hb), 6)):
                img = np.asarray(Image.open(images[idx][3]).convert("RGB")
                                 .filter(ImageFilter.GaussianBlur(blur)), np.float32)
                pc = pts[both] @ images[idx][2][:3, :3].T + images[idx][2][:3, 3]
                u = np.clip((K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int), 0, W - 1)
                v = np.clip((K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int), 0, H - 1)
                cols.append(img[v, u])
            xs.append(cols[0])
            ys.append(cols[1])
        x, y = np.concatenate(xs), np.concatenate(ys)
        # match mean and spread per channel (a regression would shrink the gain: the two passes
        # never line up pixel-exactly, e.g. hair strands, so x is noisy)
        lo, hi = np.percentile(x, 2, 0), np.percentile(x, 98, 0)
        ok = np.all((x > lo) & (x < hi), 1)
        gain = np.clip(y[ok].std(0) / x[ok].std(0), 0.8, 1.25)
        off = y[ok].mean(0) - gain * x[ok].mean(0)
        colour["head"] = (gain.tolist(), off.tolist())
        print(f"ignore masks: {len(body_ims)} body frames; head colour gain {gain.round(3)} "
              f"offset {off.round(1)} ({len(x)} point pairs, zoom ~{zoom:.1f}x)")
    return sparse, colour
