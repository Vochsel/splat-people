"""Fit an animation to a finished canonical splat (runs on Modal, in the gsplat image).

The canonical splat (one HumanOrbit orbit, trained by train_splat.py) stays as it is. On top of it:
  * K motion bases: rigid transforms over time (axis-angle + translation, a DCT in time with the t=0 value removed,
    so frame 0 is exactly the canonical splat). Each splat follows its 4 nearest bases, blended as dual
    quaternions; the blend weights are learned. Bases come from k-means on the splat, not from a skeleton.
  * a colour curve per splat (DCT in time): shading, sheen and wrinkles can change as the body moves.
  * optional (--residual R): a free per-splat offset curve on top of the bases (hair, cloth).
Supervision: the front video (every frame from the canonical splat's first camera) and, optionally, key orbits:
HumanOrbit run on single video frames, i.e. many views of one moment, registered to the canonical cameras.

Writes <out>/canon.ply, anim.json, anim.bin (for viewer/play4d.html), preview.mp4 and metrics.json.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/vol/_cache/torch")
sys.path.insert(0, "/opt/gsplat/examples")

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from datasets.colmap import Parser  # noqa: E402
from fused_ssim import fused_ssim  # noqa: E402
from gsplat.rendering import rasterization  # noqa: E402

dev = "cuda"
C0 = 0.28209479177387814


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, help="canonical orbit scene (cameras)")
    p.add_argument("--ckpt", required=True, help="canonical splat, train_splat.py final.pt")
    p.add_argument("--clip", required=True, help="dir with rgba/NNN.png: the video, cut out")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bases", type=int, default=32)
    p.add_argument("--rc", type=int, default=4, help="DCT terms for the colour curves")
    p.add_argument("--residual", type=int, default=0, help="DCT terms for free per-splat offsets; 0 = off")
    p.add_argument("--keys", default="", help="t:scene,... key orbits used for training")
    p.add_argument("--eval-keys", default="", help="t:scene,... key orbits scored at the end (held-out views)")
    p.add_argument("--key-share", type=float, default=0.5)
    p.add_argument("--arap", type=float, default=20.0)
    p.add_argument("--lpips", type=float, default=0.1)
    p.add_argument("--curriculum", type=float, default=0.6, help="share of the steps over which the fitted range "
                   "grows from frame 1 to the last frame, each new frame starting from the previous one; colour and "
                   "residual curves start after it")
    p.add_argument("--lr-motion", type=float, default=2e-4, help="Adam step of the per-frame base motion (rad; x scene scale for translation)")
    p.add_argument("--pos-weight", type=float, default=1.0, help="position vs motion in the base k-means")
    p.add_argument("--track-opac", type=float, default=0.1)
    p.add_argument("--track-tol", type=float, default=0.03, help="depth tolerance (x scene scale) for splats on the seen surface")
    p.add_argument("--flow", type=float, default=0.02, help="weight of the optical-flow tracking loss (per px)")
    return p.parse_args()


# ---------------------------------------------------------------- quaternions (w, x, y, z)

def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device)


def aa_to_q(v):
    th = v.norm(dim=-1, keepdim=True)
    s = torch.where(th < 1e-4, 0.5 - th ** 2 / 48, torch.sin(th / 2) / th.clamp_min(1e-8))
    return torch.cat([torch.cos(th / 2), v * s], -1)


def qrot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def dct(T, R):
    """[T, R] basis cos(pi j (t+0.5)/T), j = 1..R, minus its value at t = 0 (frame 0 = canonical)."""
    t = torch.arange(T, dtype=torch.float32)[:, None]
    j = torch.arange(1, R + 1, dtype=torch.float32)[None]
    b = torch.cos(math.pi * j * (t + 0.5) / T)
    return (b - b[:1]).to(dev)


def umeyama(src, dst):
    """Similarity s, R, t with dst ~ s R src + t."""
    ms_, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms_, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / xs.var(0).sum()
    return s, R, md - s * R @ ms_


def load_rgba(path, H, W):
    im = imageio.imread(path)
    assert im.shape[:2] == (H, W) and im.shape[2] == 4, (path, im.shape, H, W)
    return torch.from_numpy(im)


def main():
    a = args_()
    torch.manual_seed(0)
    np.random.seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- canonical splat and its cameras ---
    parser = Parser(data_dir=a.scene, factor=1, normalize=True, test_every=8)
    names = parser.image_names
    W, H = parser.imsize_dict[parser.camera_ids[0]]
    c2w = torch.from_numpy(parser.camtoworlds).float().to(dev)
    Ks = torch.from_numpy(np.stack([parser.Ks_dict[c] for c in parser.camera_ids])).float().to(dev)
    i0 = next(i for i, n in enumerate(names) if n.startswith("000."))
    scene_scale = parser.scene_scale * 1.1
    ck = torch.load(a.ckpt, map_location=dev)
    sp = {k: v.detach() for k, v in ck["splats"].items()}
    N = len(sp["means"])
    train_idx = [i for i in range(len(names)) if i % 8 != 0]
    A0, b0 = ck["col_A"][train_idx].mean(0).to(dev), ck["col_b"][train_idx].mean(0).to(dev)
    rgb0 = ((sp["sh0"][:, 0] * C0 + 0.5).clamp_min(0) @ A0.T + b0).clamp(0, 1)  # the viewer's colours
    means0, quats0 = sp["means"], F.normalize(sp["quats"], dim=-1)
    scales, opac = torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"])
    print(f"canonical: {N:,} splats, {W}x{H}, front camera {names[i0]}, scene scale {scene_scale:.3f}")

    # --- the video: every frame from the front camera ---
    frames = sorted((Path(a.clip) / "rgba").glob("*.png"))
    T = len(frames)
    vid = torch.stack([load_rgba(f, H, W) for f in frames]).to(dev)
    vtest = [t for t in range(T) if t % 8 == 4]
    vtrain = [t for t in range(T) if t % 8 != 4]
    print(f"video: {T} frames, {len(vtest)} held out")

    # --- key orbits: many views of one moment, registered onto the canonical cameras by their camera centres
    #     (same orbit model, same 81-frame schedule: frame n of a key orbit sits where frame n of the canonical one is)
    def load_keys(spec):
        keys = []
        for item in [s for s in spec.split(",") if s]:
            t, path = item.split(":", 1)
            run = Path(path).parent
            if not ((run / f"{run.name}.ply").exists() or (Path(path) / ".orbit-ready").exists()):
                print(f"key t={t}: {path} not ready, skipped")
                continue
            kp = Parser(data_dir=path, factor=1, normalize=True, test_every=8)
            kw, kh = kp.imsize_dict[kp.camera_ids[0]]
            common = [n for n in kp.image_names if n in names]
            src = np.stack([kp.camtoworlds[kp.image_names.index(n)][:3, 3] for n in common])
            dst = np.stack([parser.camtoworlds[names.index(n)][:3, 3] for n in common])
            s, R, tr = umeyama(src, dst)
            res = np.linalg.norm((s * (R @ src.T)).T + tr - dst, axis=1).mean() / np.linalg.norm(dst - dst.mean(0), axis=1).mean()
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = s * R, tr
            cw = np.einsum("ij,njk->nik", M, kp.camtoworlds)
            cw[:, :3, :3] /= s  # rotation part back to orthonormal; the centre keeps the scale
            imgs = torch.stack([load_rgba(os.path.splitext(p.replace("/images/", "/rgba/"))[0] + ".png", kh, kw)
                                for p in kp.image_paths])
            keys.append(dict(t=int(t), w2c=torch.linalg.inv(torch.from_numpy(cw).float()).to(dev),
                             K=torch.from_numpy(np.stack([kp.Ks_dict[c] for c in kp.camera_ids])).float().to(dev),
                             W=kw, H=kh, img=imgs.to(dev), n=len(kp.image_names), path=path))
            print(f"key t={t}: {len(kp.image_names)} views {kw}x{kh}, {len(common)} matched cameras, "
                  f"scale {s:.3f}, residual {100 * res:.1f}% of the orbit radius")
        return keys
    keys = load_keys(a.keys)
    ekeys = load_keys(a.eval_keys) if a.eval_keys else []

    w2c_all = torch.linalg.inv(c2w)
    # --- optical flow between consecutive video frames (RAFT), trusted where forward and backward agree ---
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
    h8, w8 = -(-H // 8) * 8, -(-W // 8) * 8
    grey = [((vid[t, ..., :3].float() / 255) * (vid[t, ..., 3:].float() / 255) + 0.5 * (1 - vid[t, ..., 3:].float() / 255))
            .permute(2, 0, 1)[None] for t in range(T)]
    flows = torch.zeros(T - 1, 2, H, W, dtype=torch.float16, device=dev)
    fok = torch.zeros(T - 1, H, W, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for t in range(T - 1):
            x0, x1 = (F.pad(g_ * 2 - 1, (0, w8 - W, 0, h8 - H), mode="replicate") for g_ in (grey[t], grey[t + 1]))
            fw = raft(x0, x1, num_flow_updates=12)[-1][..., :H, :W]
            bw = raft(x1, x0, num_flow_updates=12)[-1][..., :H, :W]
            ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
            gx, gy = (xs + fw[0, 0] + 0.5) / W * 2 - 1, (ys + fw[0, 1] + 0.5) / H * 2 - 1
            bwarp = F.grid_sample(bw, torch.stack([gx, gy], -1)[None], align_corners=False)
            flows[t] = fw[0].half()
            fok[t] = ((fw + bwarp).norm(dim=1)[0] < 1.0) & (vid[t, ..., 3] > 200)
    del raft
    print(f"flow: {T - 1} pairs, trusted on {fok.float().mean().item() * 100:.1f}% of pixels")
    Kf, Vf = Ks[i0], w2c_all[i0]

    def project(x):
        pc = x @ Vf[:3, :3].T + Vf[:3, 3]
        uv = pc[:, :2] / pc[:, 2:3].clamp_min(1e-4) * Kf[[0, 1], [0, 1]] + Kf[:2, 2]
        return uv, pc[:, 2]

    def visible(uv, z, s=4, tol=0.01):
        """Splats not hidden behind others, from a coarse z-buffer of the solid ones."""
        u, v = (uv[:, 0] / s).long().clamp(0, W // s - 1), (uv[:, 1] / s).long().clamp(0, H // s - 1)
        cell = v * (W // s) + u
        zb = torch.full(((H // s) * (W // s),), 1e9, device=dev)
        solid = opac > 0.5
        zb.scatter_reduce_(0, cell[solid], z[solid], "amin")
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return inside & (z <= zb[cell] + tol * scene_scale)

    # --- 2D tracks: splats seen at frame 0 carried along the chained flow (absolute targets, so no drift) ---
    with torch.no_grad():
        uv0, z0 = project(means0)
        vis0 = visible(uv0, z0, s=1, tol=a.track_tol) & (opac > a.track_opac)
        tid = torch.where(vis0)[0]
        tid = tid[torch.randperm(len(tid), device=dev)[:120000]]
        U = torch.zeros(T, len(tid), 2, device=dev)
        ok_t = torch.zeros(T, len(tid), dtype=torch.bool, device=dev)
        U[0], ok_t[0] = uv0[tid], True
        for t_ in range(1, T):
            u = U[t_ - 1]
            g = torch.stack([(u[:, 0] + 0.5) / W * 2 - 1, (u[:, 1] + 0.5) / H * 2 - 1], -1)[None, None]
            fl = F.grid_sample(flows[t_ - 1][None].float(), g, align_corners=False)[0, :, 0].T
            trust = F.grid_sample(fok[t_ - 1][None, None].float(), g, align_corners=False)[0, 0, 0] > 0.5
            U[t_] = u + fl
            ok_t[t_] = ok_t[t_ - 1] & trust
        zt = z0[tid]
    print(f"tracks: {len(tid):,} splats; still tracked at the last frame: {ok_t[-1].float().mean().item() * 100:.0f}%, "
          f"mid: {ok_t[T // 2].float().mean().item() * 100:.0f}%")

    # --- motion bases: k-means of the tracked splats on where they are AND how they move in the video,
    #     so the arm and the torso get separate bases; every splat takes the base of its nearest tracked splats ---
    K = a.bases
    with torch.no_grad():
        Uf = U.clone()
        for t_ in range(1, T):  # a lost track stays where it was last seen
            Uf[t_] = torch.where(ok_t[t_][:, None], U[t_], Uf[t_ - 1])
        mot = (Uf[::4] - Uf[:1]).permute(1, 0, 2).reshape(len(tid), -1) / H
        pos = means0[tid] / scene_scale
        feat = torch.cat([pos * a.pos_weight, mot], 1)
        cen_f = feat[torch.randperm(len(feat), device=dev)[:K]].clone()
        for _ in range(30):
            lab = torch.cdist(feat, cen_f).argmin(1)
            for k in range(K):
                m = lab == k
                if m.any():
                    cen_f[k] = feat[m].mean(0)
        cen = torch.stack([means0[tid][lab == k].mean(0) if (lab == k).any() else means0[tid[0]] for k in range(K)])
        # each splat: the vote of its 8 nearest tracked splats, then the 3 nearest other bases
        own = torch.empty(N, dtype=torch.long, device=dev)
        P = means0[tid]
        for s0 in range(0, N, 4096):
            nn_ = torch.cdist(means0[s0:s0 + 4096], P).topk(8, largest=False).indices
            own[s0:s0 + 4096] = torch.mode(lab[nn_], dim=1).values
        d = torch.cdist(means0, cen)
        d.scatter_(1, own[:, None], -1.0)
        dk, idx = d.topk(4, largest=False)
        dk = dk.clamp_min(0)
    sig = dk[:, 1].median().clamp_min(1e-4)
    print(f"bases: {K} from motion + position k-means of {len(tid):,} tracked splats")
    logits = torch.nn.Parameter(-(dk ** 2) / (2 * sig ** 2) * 0.5 + 2.0 * (torch.arange(4, device=dev) == 0))
    # base motion per frame (frame 0 stays the identity), fitted in order: a new frame starts where the last one is
    AA = torch.nn.Parameter(torch.zeros(T, K, 3, device=dev))
    TR = torch.nn.Parameter(torch.zeros(T, K, 3, device=dev))
    Phic = dct(T, a.rc)
    Ccol = torch.nn.Parameter(torch.zeros(N, a.rc, 3, device=dev))
    Rp = a.residual
    Phir = dct(T, max(Rp, 1))
    Cres = torch.nn.Parameter(torch.zeros(N, max(Rp, 1), 3, device=dev))
    colA = torch.nn.Parameter(torch.eye(3, device=dev).repeat(T, 1, 1))
    colb = torch.nn.Parameter(torch.zeros(T, 3, device=dev))
    kcol = [(torch.nn.Parameter(torch.eye(3, device=dev).repeat(k["n"], 1, 1)),
             torch.nn.Parameter(torch.zeros(k["n"], 3, device=dev))) for k in keys]
    # small learnable correction of each key orbit's registration (rotation, translation, log scale)
    kcorr = [torch.nn.Parameter(torch.zeros(7, device=dev)) for _ in keys]
    print(f"bases: {K}, sigma {sig.item():.4f}; colour {a.rc}, residual {Rp}")

    # neighbours for the as-rigid-as-possible term
    nb = torch.empty(N, 6, dtype=torch.long, device=dev)
    for s0 in range(0, N, 2048):
        dd = torch.cdist(means0[s0:s0 + 2048], means0)
        nb[s0:s0 + 2048] = dd.topk(7, largest=False).indices[:, 1:]
    nd0 = (means0[:, None] - means0[nb]).norm(dim=-1)

    def bases_at(t):
        q = aa_to_q(AA[t] * (t > 0))
        tr = TR[t] * (t > 0)
        pos = cen + tr - qrot(q, cen)  # x -> R (x - c) + c + T  ==  R x + pos
        return q, pos

    def deform(t, sel=None):
        q, pos = bases_at(t)
        ii = idx if sel is None else idx[sel]
        w = torch.softmax(logits if sel is None else logits[sel], -1)
        x = means0 if sel is None else means0[sel]
        dq = 0.5 * qmul(torch.cat([torch.zeros_like(pos[:, :1]), pos], -1), q)
        Q, D = q[ii], dq[ii]
        sgn = torch.sign((Q * Q[:, :1]).sum(-1, keepdim=True)).clamp_min(0) * 2 - 1
        qr = (w[..., None] * Q * sgn).sum(1)
        dd = (w[..., None] * D * sgn).sum(1)
        n = qr.norm(dim=-1, keepdim=True)
        qh, dh = qr / n, dd / n
        xn = qrot(qh, x) + 2 * qmul(dh, qconj(qh))[:, 1:]
        if Rp:
            xn = xn + torch.einsum("r,nrc->nc", Phir[t], Cres if sel is None else Cres[sel])
        return xn, qh

    def colours(t):  # the change is bounded (+-0.15), the same tanh as play4d.html
        return (rgb0 + 0.15 * torch.tanh(torch.einsum("r,nrc->nc", Phic[t], Ccol))).clamp(0, 1)

    def render(t, w2c, Kmat, w, h):
        x, qh = deform(t)
        rc, ra, info = rasterization(means=x, quats=qmul(qh, quats0), scales=scales, opacities=opac,
                                     colors=colours(t), viewmats=w2c[None], Ks=Kmat[None], width=w, height=h,
                                     sh_degree=None, packed=False, rasterize_mode="classic")
        return rc[0], ra[0]

    from torchmetrics.functional.image.lpips import _NoTrainLpips
    lpips_net = _NoTrainLpips(net="vgg").to(dev)

    def corr_mat(c):
        R = torch.eye(4, device=dev)
        q = aa_to_q(c[:3])
        e = torch.eye(3, device=dev)
        R3 = torch.stack([qrot(q, e[i]) for i in range(3)], 1)
        R = torch.cat([torch.cat([torch.exp(c[6]) * R3, c[3:6, None]], 1), R[3:]], 0)
        return R

    groups = [dict(params=[AA], lr=a.lr_motion), dict(params=[TR], lr=a.lr_motion * scene_scale), dict(params=[logits], lr=2e-3),
              dict(params=[colA, colb] + [p for kc in kcol for p in kc], lr=1e-3),
              dict(params=kcorr, lr=3e-4)]
    late = [dict(params=[Ccol], lr=2e-3)] + ([dict(params=[Cres], lr=2e-4 * scene_scale)] if Rp else [])
    opt = torch.optim.Adam(groups, eps=1e-8)
    opt_late = torch.optim.Adam(late, eps=1e-8)
    w2c_all = torch.linalg.inv(c2w)

    def boxes_of(img):
        m = img[..., 3] > 127
        ys, xs = torch.where(m.any(1))[0], torch.where(m.any(0))[0]
        return (ys[0].item(), ys[-1].item() + 1, xs[0].item(), xs[-1].item() + 1) if len(ys) else None

    cur_end = int(a.curriculum * a.steps)
    tmax = 1
    t0 = time.time()
    log = []
    for step in range(a.steps):
        new_tmax = min(T - 1, 1 + int((T - 1) * step / max(1, cur_end)))
        if new_tmax > tmax:
            with torch.no_grad():  # the new frames start where the last fitted one is
                AA[tmax + 1:new_tmax + 1] = AA[tmax]
                TR[tmax + 1:new_tmax + 1] = TR[tmax]
            tmax = new_tmax
        late = step >= cur_end
        bk = torch.rand(3, device=dev)
        live_keys = [kk for kk, k in enumerate(keys) if k["t"] <= tmax]
        # key orbits come in after the video fit (late), and only move the per-splat motion curves (residual) and
        # colours: they would otherwise drag one frame's base motion far from its neighbours
        on_key = late and bool(live_keys) and np.random.rand() < a.key_share
        if on_key:
            kk = int(np.random.choice(live_keys))
            k = keys[kk]
            v = int(np.random.choice([i for i in range(k["n"]) if i % 8 != 0]))
            t = k["t"]
            w2c = k["w2c"][v] @ torch.linalg.inv(corr_mat(kcorr[kk]))
            rc, ra = render(t, w2c, k["K"][v], k["W"], k["H"])
            rc = rc @ kcol[kk][0][v].T + kcol[kk][1][v] * ra
            g = k["img"][v].float() / 255
            cA, cb = kcol[kk][0][v], kcol[kk][1][v]
        else:
            pool = [t_ for t_ in vtrain if 0 < t_ <= tmax]
            recent = [t_ for t_ in pool if t_ >= tmax - 4]
            t = int(np.random.choice(recent if (np.random.rand() < 0.5 and recent) else pool))
            rc, ra = render(t, w2c_all[i0], Ks[i0], W, H)
            rc = rc @ colA[t].T + colb[t] * ra
            g = vid[t].float() / 255
            cA, cb = colA[t], colb[t]
        colors = rc + bk * (1 - ra)
        pixels = g[..., :3] * g[..., 3:4] + bk * (1 - g[..., 3:4])
        cp, pp = colors.permute(2, 0, 1)[None], pixels.permute(2, 0, 1)[None]
        loss = 0.8 * F.l1_loss(colors, pixels) + 0.2 * (1 - fused_ssim(cp, pp, padding="valid"))
        terms = {"photo": loss.item()}
        box = boxes_of((g * 255).byte())
        if a.lpips > 0 and step >= 500 and box:
            y0, y1, x0, x1 = box
            sz = 384
            hh, ww = colors.shape[:2]
            cy = np.random.randint(y0, max(y0 + 1, y1 - sz)) if y1 - y0 > sz else max(0, (y0 + y1 - sz) // 2)
            cx = np.random.randint(x0, max(x0 + 1, x1 - sz)) if x1 - x0 > sz else max(0, (x0 + x1 - sz) // 2)
            cy, cx = min(cy, hh - sz), min(cx, ww - sz)
            loss = loss + a.lpips * lpips_net(cp[..., cy:cy + sz, cx:cx + sz].clamp(0, 1),
                                              pp[..., cy:cy + sz, cx:cx + sz], normalize=True).mean()
        loss = loss + 0.01 * ((cA - torch.eye(3, device=dev)) ** 2).sum() + 0.01 * (cb ** 2).sum()
        # as rigid as possible: neighbours keep their distances (a random sample of splats each step)
        sel = torch.randint(0, N, (40000,), device=dev)
        xs, _ = deform(t, sel)
        xn, _ = deform(t, nb[sel].reshape(-1))
        dist = (xs[:, None] - xn.reshape(-1, 6, 3)).norm(dim=-1)
        la = a.arap * (dist - nd0[sel]).abs().mean() / scene_scale
        terms["arap"] = la.item()
        loss = loss + la
        # tracking: tracked splats land where the chained flow put them, at about their frame-0 depth
        if t >= 1 and a.flow > 0:
            j = torch.where(ok_t[t])[0]
            if len(j) > 100:
                j = j[torch.randint(0, len(j), (min(40000, len(j)),), device=dev)]
                xb, _ = deform(t, tid[j])
                uvb, zb = project(xb)
                err = (uvb - U[t, j]).norm(dim=-1)
                terms["track_px"] = err.median().item()
                loss = loss + a.flow * err.clamp(max=40).mean() + 2.0 * ((zb - zt[j]).abs().mean() / scene_scale)
        # smooth in time, and no drift along the front camera's line of sight (one camera cannot see depth)
        tt = min(max(t, 1), T - 2)
        acc = (AA[tt + 1] - 2 * AA[tt] + AA[tt - 1]).norm(dim=-1).mean() + \
              (TR[tt + 1] - 2 * TR[tt] + TR[tt - 1]).norm(dim=-1).mean() / scene_scale
        loss = loss + 0.5 * acc * (tt + 1 <= tmax)
        loss = loss + 0.2 * (TR[t] @ Vf[2, :3]).abs().mean() / scene_scale
        # colour and offsets: small, and like their neighbours (what no view sees stays canonical)
        if late:
            cs = torch.einsum("r,nrc->nc", Phic[t], Ccol[sel])
            cn = torch.einsum("r,nkrc->nkc", Phic[t], Ccol[nb[sel]])
            loss = loss + 0.02 * cs.abs().mean() + 0.1 * (cs[:, None] - cn).abs().mean()
            if Rp:
                rs = torch.einsum("r,nrc->nc", Phir[t], Cres[sel])
                rn = torch.einsum("r,nkrc->nkc", Phir[t], Cres[nb[sel]])
                loss = loss + (0.1 * rs.norm(dim=-1).mean() + 1.0 * (rs[:, None] - rn).norm(dim=-1).mean()) / scene_scale
        loss = loss + 1e-3 * sum((c ** 2).sum() for c in kcorr)
        loss.backward()
        if on_key:
            for p_ in (AA, TR, logits):
                p_.grad = None
        opt.step()
        opt.zero_grad(set_to_none=True)
        if late:
            opt_late.step()
        opt_late.zero_grad(set_to_none=True)
        if step % 250 == 0:
            print(" ".join(f"{k} {v:.4f}" for k, v in terms.items()), flush=True)
            print(f"step {step} loss {loss.item():.4f} {'key' if on_key else 'video'} t={t} tmax={tmax} "
                  f"{time.time() - t0:.0f}s", flush=True)
            log.append(dict(step=step, loss=loss.item()))
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss {loss.item()} at step {step}")

    # --- scores: held-out video frames (front) and held-out views of every eval key orbit ---
    def psnr(x, y):
        return (-10 * torch.log10(F.mse_loss(x, y).clamp_min(1e-10))).item()

    def colour_fit(src, dst, m):
        s, d_ = src[m], dst[m]
        X = torch.cat([s, torch.ones_like(s[:, :1])], 1)
        sol = torch.linalg.lstsq(X, d_).solution
        return (src @ sol[:3] + sol[3]).clamp(0, 1)

    @torch.no_grad()
    def score(rc, ra, g):
        r = rc + (1 - ra)
        gt = g[..., :3] * g[..., 3:4] + (1 - g[..., 3:4])
        box = boxes_of((g * 255).byte())
        if box is None:
            return None
        y0, y1, x0, x1 = box
        m = (g[..., 3] > 0.95) & (ra[..., 0] > 0.95)
        if m.sum() > 1000:
            r = torch.where(ra > 0.5, colour_fit(r, gt, m), r)
        r, gt = r[y0:y1, x0:x1], gt[y0:y1, x0:x1]
        return dict(psnr=psnr(r, gt), lpips=lpips_net(r.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None],
                                                      normalize=True).item())

    metrics = {"args": vars(a), "log": log, "minutes": (time.time() - t0) / 60}
    with torch.no_grad():
        rows = [score(*render(t, w2c_all[i0], Ks[i0], W, H), vid[t].float() / 255) for t in vtest]
        metrics["video_heldout"] = {k: float(np.mean([r[k] for r in rows if r])) for k in ("psnr", "lpips")}
        for ek in ekeys:
            rows = []
            for v in range(0, ek["n"], 8):  # every 8th view: held out of training for trained keys
                rows.append(score(*render(ek["t"], ek["w2c"][v], ek["K"][v], ek["W"], ek["H"]), ek["img"][v].float() / 255))
            # registration of the key orbits is approximate; with a learned correction for trained keys
            metrics[f"key_t{ek['t']}"] = {k: float(np.mean([r[k] for r in rows if r])) for k in ("psnr", "lpips")}
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("args", "log")}, indent=1))

    # --- preview: four orbit cameras around the canonical splat, the video next to the front view ---
    with torch.no_grad():
        cams = [i0] + [next(i for i, n in enumerate(names) if n.startswith(f"{f:03d}.")) for f in (20, 40, 60)
                       if any(n.startswith(f"{f:03d}.") for n in names)]
        wr = imageio.get_writer(out / "preview.mp4", fps=16, codec="libx264", macro_block_size=1,
                                ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"])
        for t in range(T):
            tiles = [(vid[t, ..., :3].float() / 255 * vid[t, ..., 3:].float() / 255 + (1 - vid[t, ..., 3:].float() / 255))]
            for c in cams:
                rc, ra = render(t, w2c_all[c], Ks[c], W, H)
                tiles.append((rc + (1 - ra)).clamp(0, 1))
            fr = torch.cat(tiles, 1)[::2, ::2]
            wr.append_data((fr * 255).round().byte().cpu().numpy())
        wr.close()

    # --- export for viewer/play4d.html ---
    with torch.no_grad():
        # viewer frame: up from the orbit's camera circle, the front camera on +z, 1.7 tall, centred
        cc = c2w[:, :3, 3].cpu().numpy()
        _, _, vt = np.linalg.svd(cc - cc.mean(0))
        up = vt[2]
        if np.dot(up, -c2w[:, :3, 1].mean(0).cpu().numpy()) < 0:
            up = -up
        x = means0.cpu().numpy()
        o = opac.cpu().numpy() > 0.1
        hgt = x[o] @ up
        lo, hi = np.percentile(hgt, 0.5), np.percentile(hgt, 99.5)
        cxy = np.median(x[o], 0)
        cxy = cxy - (cxy @ up) * up + lo * up  # feet at y = 0
        f = c2w[i0, :3, 3].cpu().numpy() - cxy
        f = f - (f @ up) * up
        zf = f / np.linalg.norm(f)
        xr = np.cross(up, zf)
        s = 1.7 / (hi - lo)
        M = np.eye(4)
        M[:3, :3] = s * np.stack([xr, up, zf])
        M[:3, 3] = -M[:3, :3] @ cxy
        cam = (M @ np.append(c2w[i0, :3, 3].cpu().numpy(), 1))[:3]
        # canonical splat, standard 3DGS ply with only the base colour
        sh0 = (rgb0 - 0.5) / C0
        data = torch.cat([means0, sh0, sp["opacities"][:, None], sp["scales"], quats0], 1).float().cpu().numpy()
        props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
                 "rot_0", "rot_1", "rot_2", "rot_3"]
        head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {N}\n"
        head += "".join(f"property float {p}\n" for p in props) + "end_header\n"
        with open(out / "canon.ply", "wb") as fh:
            fh.write(head.encode())
            fh.write(data.astype("<f4").tobytes())
        # skin: 4 x (weight u8 | base index << 8), weights summing to 255
        w = torch.softmax(logits, -1)
        wq = (w * 255).floor()
        wq[:, 0] += 255 - wq.sum(1)
        skin = (wq.long() + (idx.long() << 8)).to(torch.int32).cpu().numpy().astype("<u2")
        # per-splat curves: colour (rc x 3) then residual (residual x 3), padded to whole RGBA texels
        per = [Ccol.reshape(N, -1)] + ([Cres.reshape(N, -1)] if Rp else [])
        cur = torch.cat(per, 1)
        P = -(-cur.shape[1] // 4)
        cur = F.pad(cur, (0, 4 * P - cur.shape[1])).cpu().numpy().astype("<f2")
        with open(out / "anim.bin", "wb") as fh:
            fh.write(skin.tobytes())
            fh.write(cur.tobytes())
        fr = []
        for t in range(T):
            q, pos = bases_at(t)
            fr.append(torch.cat([q[:, 1:], q[:, :1], pos], 1).cpu().numpy().ravel().tolist())  # (x,y,z,w), pos
        (out / "anim.json").write_text(json.dumps(dict(
            N=N, T=T, fps=16, K=K, rc=a.rc, rp=Rp, planes=P, skinBytes=int(skin.nbytes), matrix=M.T.ravel().tolist(),
            camera=cam.tolist(), frames=[[round(v, 6) for v in f_] for f_ in fr])))
        metrics["export"] = dict(N=N, planes=P, bin_mb=round((skin.nbytes + cur.nbytes) / 1e6, 1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"exported {N:,} splats, {P} curve texels each -> {out}")


if __name__ == "__main__":
    main()
