"""Eye masks: the video model makes the eyes look into the camera in every view, so the gaze differs
from frame to frame. Only the frontal views (where "into the camera" is "straight ahead") are allowed
to train the eyes; in every other view the eye regions give no training signal.

    make_masks(out)  ->  out/ignore/<frame>.png  (white = no loss here), out/check_eyes.jpg

The eyes are found once, in the most frontal frame (MediaPipe), placed in 3D on the proxy mesh, and
projected into every other frame with the exact cameras.
"""

import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

import face
from proxy_cams import GLTF_TO_BLENDER

CORNERS = ((33, 133), (362, 263))  # MediaPipe: outer/inner corner of each eye


def read_sparse(sparse: Path):
    """COLMAP binary model written by proxy_cams.build_sparse -> {cam_id: K}, [(name, cam_id, w2c)]."""
    cams = {}
    with open(sparse / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, _, W, H, fx, fy, cx, cy = struct.unpack("<iiQQ4d", f.read(56))
            cams[cid] = (np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), W, H)
    images = []
    with open(sparse / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I4d3dI", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            f.read(24 * struct.unpack("<Q", f.read(8))[0])
            R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                          [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                          [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = R, (tx, ty, tz)
            images.append((name.decode(), cid, w2c))
    return cams, images


def make_masks(out: Path, frontal_deg: float = 15.0, grow: float = 1.1) -> int:
    """Returns the number of frames that got an eye mask (0 if no frontal face was found)."""
    cams, images = read_sparse(out / "sparse")
    frames = out / "frames"
    # most frontal frame among the largest faces (the head orbit comes first in the combo shot)
    best = None
    for name, cid, w2c in images[:: max(1, len(images) // 120)]:
        img = Image.open(frames / name)
        r = face._detect(img)
        if not r.face_landmarks:
            continue
        m = np.array(r.facial_transformation_matrixes[0])
        yaw = abs(float(np.degrees(np.arctan2(m[0, 2], m[2, 2]))))
        lm = np.array([[p.x * img.width, p.y * img.height] for p in r.face_landmarks[0]])
        size = np.linalg.norm(lm[33] - lm[263])
        score = yaw - 0.05 * size  # frontal first, then the closer view
        if yaw < 12 and (best is None or score < best[0]):
            best = (score, name, cid, w2c, lm)
    if best is None:
        print("eyes: no frontal face found, no masks")
        return 0
    _, name0, cid0, w2c0, lm = best
    K, W, H = cams[cid0]
    mesh = trimesh.load(out / "proxy.glb", force="mesh")
    pts = trimesh.sample.sample_surface(mesh, 600_000)[0] @ GLTF_TO_BLENDER.T
    pc = pts @ w2c0[:3, :3].T + w2c0[:3, 3]
    uv = np.stack([K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]], 1)
    c2w0 = np.linalg.inv(w2c0)
    eyes = []  # (centre in world, radius in world)
    for a, b in CORNERS:
        px = (lm[a] + lm[b]) / 2
        near = np.where((np.linalg.norm(uv - px, axis=1) < 8) & (pc[:, 2] > 0))[0]  # mesh points under the eye
        if not len(near):
            print("eyes: no proxy surface under an eye, no masks")
            return 0
        hit = pts[near[np.argmin(pc[near, 2])]]  # the front-most one
        z = (w2c0[:3, :3] @ hit + w2c0[:3, 3])[2]
        eyes.append((hit, grow * np.linalg.norm(lm[a] - lm[b]) * z / K[0, 0]))
    mid = (eyes[0][0] + eyes[1][0]) / 2
    fwd = c2w0[:3, 3] - mid
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)

    ign = out / "ignore"
    ign.mkdir(exist_ok=True)
    for f in ign.glob("*.png"):
        f.unlink()
    n, sheet = 0, []
    for name, cid, w2c in images:
        K, W, H = cams[cid]
        d = np.linalg.inv(w2c)[:3, 3] - mid
        d[2] = 0
        ang = float(np.degrees(np.arccos(np.clip(d @ fwd / np.linalg.norm(d), -1, 1))))
        if ang <= frontal_deg or ang >= 115:  # frontal views own the eyes; from behind they are hidden
            continue
        m = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(m)
        for c, rad in eyes:
            pc = w2c[:3, :3] @ c + w2c[:3, 3]
            u, v, r = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2], rad * K[0, 0] / pc[2]
            dr.ellipse((u - r, v - 0.7 * r, u + r, v + 0.7 * r), fill=255)
        m.save(ign / name)
        n += 1
        if n % max(1, len(images) // 12) == 0 and len(sheet) < 8:
            img = Image.open(frames / name).convert("RGB")
            sheet.append(Image.composite(Image.new("RGB", img.size, (255, 0, 0)), img,
                                         m.point(lambda a: a // 2)).resize((270, 480)))
    if sheet:
        s = Image.new("RGB", (270 * len(sheet), 480))
        for k, t in enumerate(sheet):
            s.paste(t, (270 * k, 0))
        s.save(out / "check_eyes.jpg", quality=88)
    print(f"eyes: found in {name0}; masked in {n} of {len(images)} frames (frontal +-{frontal_deg:g} deg own the eyes)")
    return n


def proxy_masks(out: Path) -> int:
    """Silhouette of the proxy mesh in every frame -> out/proxy_mask/<frame>.png.
    The cameras are exact for the proxy, so where the video draws a limb far outside this silhouette
    (or leaves a hole inside it) that frame is wrong; the trainer ignores those regions."""
    from PIL import ImageFilter
    cams, images = read_sparse(out / "sparse")
    mesh = trimesh.load(out / "proxy.glb", force="mesh")
    pts = trimesh.sample.sample_surface(mesh, 1_500_000)[0] @ GLTF_TO_BLENDER.T
    dst = out / "proxy_mask"
    dst.mkdir(exist_ok=True)
    for f in dst.glob("*.png"):
        f.unlink()
    for name, cid, w2c in images:
        K, W, H = cams[cid]
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        ok = pc[:, 2] > 0.05
        u = np.round(K[0, 0] * pc[ok, 0] / pc[ok, 2] + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * pc[ok, 1] / pc[ok, 2] + K[1, 2]).astype(int)
        ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        m = np.zeros((H, W), np.uint8)
        m[v[ins], u[ins]] = 255
        Image.fromarray(m).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(7)).save(dst / name)
    print(f"proxy masks: {len(images)} frames")
    return len(images)


if __name__ == "__main__":
    import sys
    make_masks(Path("out") / sys.argv[1])
    proxy_masks(Path("out") / sys.argv[1])
