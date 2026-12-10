# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "scipy", "pillow", "rtmlib", "onnxruntime", "opencv-python-headless"]
# ///
"""Put bones in a splat of a person standing in the usual A-pose, so the browser can bend and jiggle it.

    uv run pipeline/rig.py ben          # viewer/public/splats/ben.ply -> ben.rig.json, ben.skin.bin (+ ben.rigview.png)

1. Body keypoints (RTMPose, through rtmlib) on a front render of the splat itself, not the photo: the orbit model
   sometimes moves the arms, and the render lines up with the splat exactly.
2. Each joint sits halfway between the front and back surface of the splats around it.
3. Skin weights from the distance to each bone's surface (capsules: thin arms, a fat elliptical torso), so an arm
   hanging against the torso doesn't take the side of the torso with it. Four bones per splat, blended over ~1 cm.
4. A soft "jiggle" bone for the belly, blended on top.

Joints are written in the viewer's world space (the same transform index.html gives the splat: centre, rotation,
height 1.7, y up, facing +z). The skin is a binary sidecar: N x 4 bone indices (uint8) then N x 4 weights (uint8).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).parent.parent
SPLATS = ROOT / "viewer" / "public" / "splats"

COCO = "nose leye reye lear rear lsho rsho lelb relb lwri rwri lhip rhip lkne rkne lank rank".split()


def load_splat(name):
    path = SPLATS / f"{name}.ply"
    raw = path.read_bytes()
    head = raw[: raw.index(b"end_header\n") + 11]
    props = [l.split()[-1].decode() for l in head.split(b"\n") if l.startswith(b"property")]
    d = np.frombuffer(raw, dtype=np.float32, offset=len(head)).reshape(-1, len(props))
    meta = json.loads((SPLATS / f"{name}.json").read_text())
    R, s = np.array(meta["rotation"]), 1.7 / meta["height"]
    p = (d[:, :3] - meta["center"]) @ R.T * s
    op = 1 / (1 + np.exp(-d[:, props.index("opacity")]))
    rgb = np.clip(0.5 + 0.2821 * d[:, [props.index(f"f_dc_{i}") for i in range(3)]], 0, 1)
    return p, op, rgb


PX = 1.9 / 1400  # metres per pixel of the front render (1400 px tall, a little more than the person)


def render_front(p, op, rgb):
    """An orthographic front view of the splat (painter's order, small discs) on studio grey, so the keypoints are
    found on the splat's own pose: the orbit model can move arms from where they were in the photo."""
    W, H = 900, 1400
    img = np.full((H, W, 3), 0.78)
    u = np.round(p[:, 0] / PX + W / 2).astype(int)
    v = np.round((0.95 - p[:, 1]) / PX).astype(int)
    m = (op > 0.2) & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
    o = np.argsort(p[m, 2])  # far (−z) first; the camera looks from +z
    uu, vv, cc, aa = u[m][o], v[m][o], rgb[m][o], np.clip(op[m][o], 0, 1)[:, None]
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            img[vv + dv, uu + du] = img[vv + dv, uu + du] * (1 - aa) + cc * aa
    return (img * 255).astype(np.uint8)


def keypoints(img_rgb):
    from rtmlib import Body
    kp, sc = Body(mode="performance", backend="onnxruntime", device="cpu")(img_rgb[:, :, ::-1].copy())
    i = int(np.argmax(sc.mean(1)))
    return dict(zip(COCO, kp[i]))


def lift(kp2, p, op, W=900):
    """Front-render pixel -> splat (x, y) exactly; z halfway between the front and back surface around it."""
    solid = p[op > 0.4]
    top, bot = np.percentile(solid[:, 1], 99.8), np.percentile(solid[:, 1], 0.2)
    to_xy = lambda u, v: np.array([(u - W / 2) * PX, 0.95 - v * PX])

    def z_at(xy, r=0.035):
        near = solid[np.hypot(solid[:, 0] - xy[0], solid[:, 1] - xy[1]) < r]
        if len(near) < 20:
            near = solid[np.hypot(solid[:, 0] - xy[0], solid[:, 1] - xy[1]) < 2.5 * r]
        if len(near) < 5:
            return float(np.median(solid[:, 2]))
        return float((np.percentile(near[:, 2], 8) + np.percentile(near[:, 2], 92)) / 2)

    J = {}
    for n, (u, v) in kp2.items():
        xy = to_xy(u, v)
        J[n] = np.array([xy[0], xy[1], z_at(xy)])
    return J, top, bot


def skeleton(J, top, bot):
    mid = lambda a, b, t=0.5: J[a] + (J[b] - J[a]) * t if isinstance(a, str) else a + (b - a) * t
    pelvis = (J["lhip"] + J["rhip"]) / 2
    neck = (J["lsho"] + J["rsho"]) / 2
    neck = neck + np.array([0, 0.015, 0])
    headc = (J["lear"] + J["rear"]) / 2
    headc[2] = (headc[2] + J["nose"][2]) / 2 - 0.01
    headtop = np.array([headc[0], top, headc[2]])
    spine = mid(pelvis, neck, 0.33)
    chest = mid(pelvis, neck, 0.68)
    floor = bot

    joints = {"pelvis": pelvis, "spine": spine, "chest": chest, "neck": neck, "head": headc, "headtop": headtop}
    for s in "lr":
        joints[f"{s}sho"] = J[f"{s}sho"]
        joints[f"{s}clav"] = mid(neck, J[f"{s}sho"], 0.25)
        joints[f"{s}elb"] = J[f"{s}elb"]
        joints[f"{s}wri"] = J[f"{s}wri"]
        joints[f"{s}hand"] = J[f"{s}wri"] + (J[f"{s}wri"] - J[f"{s}elb"]) * 0.55
        joints[f"{s}hip"] = J[f"{s}hip"]
        joints[f"{s}kne"] = J[f"{s}kne"]
        ank = J[f"{s}ank"].copy()
        ank[1] = max(ank[1], floor + 0.07)
        joints[f"{s}ank"] = ank
        joints[f"{s}toe"] = np.array([ank[0], floor + 0.025, ank[2] + 0.13])
    # belly jiggle: from the spine to the front of the belly
    joints["bellytip"] = spine + np.array([0, -0.01, 0.13])

    # name, head joint, tail joint, parent, stiffness (0..1), jiggle?
    B = [
        ("hips", "pelvis", "spine", None),
        ("spine", "spine", "chest", "hips"),
        ("chest", "chest", "neck", "spine"),
        ("neck", "neck", "head", "chest"),
        ("head", "head", "headtop", "neck"),
    ]
    for s in "lr":
        B += [
            (f"{s}clav", "neck", f"{s}sho", "chest"),
            (f"{s}upperarm", f"{s}sho", f"{s}elb", f"{s}clav"),
            (f"{s}forearm", f"{s}elb", f"{s}wri", f"{s}upperarm"),
            (f"{s}hand", f"{s}wri", f"{s}hand", f"{s}forearm"),
            (f"{s}thigh", f"{s}hip", f"{s}kne", "hips"),
            (f"{s}shin", f"{s}kne", f"{s}ank", f"{s}thigh"),
            (f"{s}foot", f"{s}ank", f"{s}toe", f"{s}shin"),
        ]
    B.append(("belly", "spine", "bellytip", "hips"))
    return joints, B


# limb radius as a fraction of shoulder width (shoulder to shoulder), torso bones are elliptical (flatter front-to-back)
RADIUS = {"hips": 0.44, "spine": 0.5, "chest": 0.56, "neck": 0.18, "head": 0.3, "clav": 0.16, "upperarm": 0.13,
          "forearm": 0.12, "hand": 0.12, "thigh": 0.25, "shin": 0.17, "foot": 0.15}
TORSO = {"hips", "spine", "chest"}


def seg_dist(p, a, b, zscale=1.0):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    off = p - (a + t[:, None] * ab)
    off[:, 2] *= zscale
    return np.linalg.norm(off, axis=1)


def capsule_weights(p, joints, bones, tau=0.011, sigma_jiggle=0.11):
    """Distance from each splat to each bone's surface (segment distance minus the limb's radius), soft-min blended.
    Unlike plain distance-to-bone, a splat on the side of the torso stays with the torso even when the arm's
    bone is nearer, because the torso is fat and the arm is thin."""
    shoulders = np.linalg.norm(joints["lsho"] - joints["rsho"])
    body = [b for b in bones if b[0] != "belly"]
    D = np.zeros((len(p), len(body)), np.float32)
    for bi, (name, h, t, _) in enumerate(body):
        kind = name[1:] if name[0] in "lr" and name[1:] in RADIUS else name
        torso = kind in TORSO
        D[:, bi] = seg_dist(p, joints[h], joints[t], zscale=1.6 if torso else 1.0) - RADIUS[kind] * shoulders
    # soft-min blend: bones within a few cm of the nearest one share the splat
    W = np.exp(-(D - D.min(1, keepdims=True)) / tau)
    top4 = np.argsort(-W, 1)[:, :4]
    w4 = np.take_along_axis(W, top4, 1)
    w4 /= w4.sum(1, keepdims=True)

    # belly jiggle on top: splats on the front of the belly, fading out with distance from the belly tip
    bi_belly = len(bones) - 1
    tip, sp = joints["bellytip"], joints["spine"]
    r = np.linalg.norm((p - tip) * np.array([1.0, 1.3, 1.6]), axis=1)
    front = np.clip((p[:, 2] - sp[2]) / 0.05, 0, 1)
    torso_idx = [i for i, b in enumerate(body) if b[0] in ("hips", "spine")]
    on_torso = np.isin(top4[:, 0], torso_idx)
    jw = np.clip(1 - (r / sigma_jiggle) ** 2, 0, 1) ** 2 * front * on_torso * 0.85
    # where the belly moves a splat, it takes the weakest of the four slots; the other three share the rest
    j = jw > 0
    w3 = w4[j, :3] / w4[j, :3].sum(1, keepdims=True)
    w4[j, :3] = w3 * (1 - jw[j, None])
    w4[j, 3] = jw[j]
    top4[j, 3] = bi_belly
    return top4, w4


def quantise(top4, w4):
    q = np.floor(w4 * 255).astype(int)
    rem = 255 - q.sum(1)
    q[np.arange(len(q)), np.argmax(w4, 1)] += rem
    return top4.astype(np.uint8), np.clip(q, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    a = ap.parse_args()
    p, op, rgb = load_splat(a.name)
    view = render_front(p, op, rgb)
    from PIL import Image
    Image.fromarray(view).save(SPLATS / f"{a.name}.rigview.png")
    kp2 = keypoints(view)
    J, top, bot = lift(kp2, p, op)
    joints, bones = skeleton(J, top, bot)
    print(f"{a.name}: {len(p):,} splats, {len(bones)} bones; skinning…", flush=True)
    top4, w4 = capsule_weights(p, joints, bones)
    idx, w = quantise(top4, w4)
    (SPLATS / f"{a.name}.skin.bin").write_bytes(idx.tobytes() + w.tobytes())
    rig = {
        "splats": len(p),
        "joints": {k: [round(float(x), 5) for x in v] for k, v in joints.items()},
        "bones": [{"name": n, "head": h, "tail": t, "parent": par} for n, h, t, par in bones],
        "skin": f"{a.name}.skin.bin",
    }
    (SPLATS / f"{a.name}.rig.json").write_text(json.dumps(rig, indent=1))
    print(f"-> {SPLATS / (a.name + '.rig.json')}")


if __name__ == "__main__":
    main()
