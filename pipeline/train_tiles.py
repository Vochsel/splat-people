"""Merge overlapping close-up orbits into ONE splat (runs on Modal, in the gsplat image).

Each close-up ("tile") is a HumanOrbit orbit of a crop of the same front image, so the person fills the frame and
the video model spends its resolution on a third of the body. Every tile has its own cameras, in its own world and
scale. A full-body orbit of the same image ("base") gives the common world.

  1. initial fit   frame 0 of every orbit is a known crop of the same photo, so a pixel in a tile's frame 0 and
                   a pixel in the base's frame 0 are the same surface point. With each splat's depth there, that
                   gives 3D-3D pairs -> similarity transform (scale, rotation, shift) tile world -> base world.
  2. refinement    the transform is tuned so the tile's frames, all round the orbit, match renders of the base
                   splat from the transformed cameras (colour + silhouette).
  3. training      one splat on all tiles' frames. Where tiles overlap, each tile's weight ramps to zero towards
                   its cut edge and the neighbour's ramps up, so the seam is a cross-fade, not a line. The cut
                   edges themselves (where the body leaves the frame) get no weight at all.

    python train_tiles.py --spec /vol/x/tiles.json --result /vol/x/gsplat2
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
sys.path.insert(0, str(Path(__file__).parent))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from datasets.colmap import Parser  # noqa: E402
from fused_ssim import fused_ssim  # noqa: E402
from gsplat.rendering import rasterization  # noqa: E402
from gsplat.strategy import MCMCStrategy  # noqa: E402
from train_splat import C0, blur, colour_fit, sharpness, sibling  # noqa: E402
from utils import rgb_to_sh  # noqa: E402

dev = "cuda"
VOL = Path("/vol")


def load_scene(name):
    """Frames, cut-outs and cameras of one orbit, in that orbit's own (normalised) world."""
    scene = VOL / name / "scene"
    p = Parser(data_dir=str(scene), factor=1, normalize=True, test_every=8)
    W, H = p.imsize_dict[p.camera_ids[0]]
    rgba = torch.stack([torch.from_numpy(imageio.imread(sibling(f, "rgba"))) for f in p.image_paths]).to(dev)
    meta = json.loads((scene / "anchor" / "front.json").read_text())
    ck = torch.load(VOL / name / "gsplat2" / "ckpts" / "final.pt", map_location=dev)
    return dict(name=name, names=p.image_names, W=W, H=H, rgba=rgba, meta=meta, splat=ck["splats"],
                colA=ck["col_A"].mean(0).to(dev), colb=ck["col_b"].mean(0).to(dev),
                c2w=torch.from_numpy(p.camtoworlds).float().to(dev),
                K=torch.from_numpy(np.stack([p.Ks_dict[c] for c in p.camera_ids])).float().to(dev),
                i0=p.image_names.index(meta["frame"]), scale=p.scene_scale, points=p.points)


def render(sp, c2w, K, W, H, depth=False, sh_degree=0):
    colors = torch.cat([sp["sh0"], sp["shN"]], 1)
    rc, ra, info = rasterization(
        means=sp["means"], quats=sp["quats"], scales=torch.exp(sp["scales"]), opacities=torch.sigmoid(sp["opacities"]),
        colors=colors, viewmats=torch.linalg.inv(c2w)[None], Ks=K[None], width=W, height=H, sh_degree=sh_degree,
        packed=False, rasterize_mode="classic", render_mode="RGB+ED" if depth else "RGB")
    return rc[0], ra[0], info


def rotvec_to_mat(w):
    th = w.norm().clamp_min(1e-8)
    k = w / th
    Kx = torch.zeros(3, 3, device=w.device)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, device=w.device) + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)


def umeyama(src, dst):
    """Similarity dst ~ s R src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = torch.linalg.svd(b.T @ a / len(src))
    d = torch.ones(3, device=src.device)
    if torch.linalg.det(U) * torch.linalg.det(Vt) < 0:
        d[2] = -1
    R = U @ torch.diag(d) @ Vt
    s = (S * d).sum() / a.pow(2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def move_cam(c2w, s, R, t):
    """Camera pose after the world is transformed by x -> s R x + t."""
    out = torch.eye(4, device=c2w.device)
    out[:3, :3] = R @ c2w[:3, :3]
    out[:3, 3] = s * R @ c2w[:3, 3] + t
    return out


def unproject(u, v, z, K, c2w):
    x = torch.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    return x @ c2w[:3, :3].T + c2w[:3, 3]


def mat_to_quat(R):
    """Rotation matrix -> quaternion (w, x, y, z)."""
    m = R.cpu().numpy().astype(np.float64)
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return torch.tensor([w, x, y, z], dtype=torch.float32, device=R.device)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


@torch.no_grad()
def composite(a, spec, base, tiles, log, result):
    """No retraining: each tile's own splat is moved into the base world, and its splats' opacity follows the same
    cross-fade ramp as a function of HEIGHT, so in an overlap one tile fades out exactly as the other fades in.
    Opacity o becomes 1 - (1 - o)^w: two coincident layers with weights w and 1 - w then block exactly as much
    light as one layer did."""
    # up axis: normal of the base orbit's camera circle (as the viewer's orientation does)
    cams = base["c2w"][:, :3, 3]
    _, _, vt = torch.linalg.svd(cams - cams.mean(0))
    up = vt[2]
    if up @ (-base["c2w"][:, :3, 1].mean(0)) < 0:
        up = -up
    parts = []
    for t in tiles:
        ss, Rr, tt = t["sim"]
        sp = t["splat"]
        means = ss * sp["means"] @ Rr.T + tt
        # frame-0 row <-> height, from the surface points the alignment used
        us, vs, Xw = t["fit_pts"]
        hgt = Xw @ up
        A = torch.stack([vs, torch.ones_like(vs)], -1)
        slope, icpt = torch.linalg.lstsq(A, hgt[:, None]).solution[:, 0]
        rows = ((means @ up) - icpt) / slope  # the frame-0 row each splat's height corresponds to
        w = t["wgt"][:, 0, 0]
        # beyond the frame, use the edge's weight: 0 at a cut edge shared with a neighbour, 1 at a free edge
        # (top of the head, soles of the shoes)
        wt = w[rows.round().long().clamp(0, len(w) - 1)]
        op = torch.sigmoid(sp["opacities"])
        op2 = 1 - (1 - op).clamp(1e-6, 1).pow(wt)
        keep = (op2 > 0.004) & torch.isfinite(means).all(1)
        rgb = ((sp["sh0"][:, 0] * C0 + 0.5) @ t["colA"].T + t["colb"]).clamp(0, 1)  # this orbit's own tone, folded in
        parts.append(dict(means=means[keep], scales=sp["scales"][keep] + math.log(ss.item()),
                          quats=quat_mul(mat_to_quat(Rr)[None], F.normalize(sp["quats"][keep], dim=-1)),
                          opacities=torch.logit(op2[keep].clamp(1e-5, 1 - 1e-5)),
                          sh0=((rgb[keep] - 0.5) / C0)[:, None, :], shN=torch.zeros(int(keep.sum()), 15, 3, device=dev)))
        print(f"{t['name']}: {int(keep.sum()):,} of {len(op):,} splats kept; row/height fit slope {slope.item():.5f}")
    splats = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    lpips_net = None
    try:
        from torchmetrics.functional.image.lpips import _NoTrainLpips
        lpips_net = _NoTrainLpips(net="vgg").to(dev)
    except Exception:
        pass
    for t in tiles:  # held-out frames of each tile, in the rows it fully owns
        rows_ = []
        for k, j in enumerate(range(0, len(t["names"]), 8)):
            rc, ra, _ = render(splats, t["cams"][j], t["K"][j], t["W"], t["H"])
            r = (rc + (1 - ra)).clamp(0, 1).permute(2, 0, 1)
            g = t["rgba"][j].float() / 255
            ga = g[..., 3:4]
            gt = (g[..., :3] * ga + (1 - ga)).permute(2, 0, 1)
            full = (t["wgt"][:, 0, 0] > 0.99)[:, None].expand(t["H"], t["W"])
            inner = (ga[..., 0] > 0.95) & (ra[..., 0] > 0.95) & full
            if inner.sum() < 1000:
                continue
            rcc = colour_fit(r, gt, inner) * ra[..., 0][None] + r * (1 - ra[..., 0][None])
            ys = torch.where(full.any(1))[0]
            sl = (slice(None), slice(ys[0].item(), ys[-1].item() + 1), slice(None))
            rows_.append(dict(psnr=(-10 * torch.log10(F.mse_loss(rcc[sl], gt[sl]).clamp_min(1e-10))).item(),
                              lpips=lpips_net(rcc[sl][None], gt[sl][None], normalize=True).item() if lpips_net else float("nan"),
                              sharp=sharpness(r, inner) / max(sharpness(gt, inner), 1e-12)))
            if k % 3 == 0:
                imageio.imwrite(result / "eval" / f"{t['name']}_{t['names'][j].rsplit('.', 1)[0]}.jpg",
                                (torch.cat([r, gt], 2).permute(1, 2, 0) * 255).round().byte().cpu().numpy(), quality=92)
        ev = {k: float(np.mean([r[k] for r in rows_])) for k in ("psnr", "lpips", "sharp")}
        log["eval"].append(dict(tile=t["name"], **ev))
        print(f"[eval] {t['name']}: PSNR {ev['psnr']:.2f} LPIPS {ev['lpips']:.3f} sharpness {ev['sharp']:.2f} of frame")
    log["gaussians"] = len(splats["means"])
    log["mode"] = "composite"
    log["eval"].append(dict(round="final", gaussians=log["gaussians"],
                            all={k: float(np.mean([e[k] for e in log["eval"]])) for k in ("psnr", "lpips", "sharp")}))
    (result / "metrics.json").write_text(json.dumps(log, indent=1))
    m = len(splats["means"])
    data = torch.cat([splats["means"], splats["sh0"][:, 0], torch.zeros(m, 45, device=dev), splats["opacities"][:, None],
                      splats["scales"], F.normalize(splats["quats"], dim=-1)], 1).float().cpu().numpy()
    props = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(data)}\n"
    head += "".join(f"property float {p}\n" for p in props) + "end_header\n"
    with open(result / "export.ply", "wb") as f:
        f.write(head.encode())
        f.write(data.astype("<f4").tobytes())
    torch.save({"splats": splats}, result / "ckpts" / "final.pt")
    print(f"export: {m:,} splats (composite of {len(tiles)} tiles)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--cap", type=int, default=1_500_000)
    ap.add_argument("--lpips", type=float, default=0.1)
    ap.add_argument("--mode", choices=["composite", "retrain"], default="composite",
                    help="composite: move each tile's own (sharp) splat into the shared space and cross-fade them by "
                         "height. retrain: train one new splat on all tiles' frames (came out blurry on maya)")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    spec = json.loads(Path(a.spec).read_text())
    result = Path(a.result)
    (result / "eval").mkdir(parents=True, exist_ok=True)
    (result / "ckpts").mkdir(exist_ok=True)
    log = {"spec": spec, "fit": [], "eval": []}

    base = load_scene(spec["base"])
    # box: the tile's crop of the photo (for the alignment). span: the rows of the photo it owns in the merge
    # (default: its box), e.g. the base orbit itself below the collar and a head close-up above it
    tiles = [dict(load_scene(t["name"]), box=t["box"], span=t.get("span", [t["box"][1], t["box"][3]]))
             for t in spec["tiles"]]
    print(f"base {base['name']}: {len(base['names'])} frames {base['W']}x{base['H']}")
    with torch.no_grad():
        bd, ba, _ = render(base["splat"], base["c2w"][base["i0"]], base["K"][base["i0"]], base["W"], base["H"], depth=True)
        bdepth, balpha = bd[..., 3], ba[..., 0]
    Mb = torch.tensor(base["meta"]["pre_to_src"] + [[0, 0, 1]], device=dev, dtype=torch.float32)  # base pre px -> source px
    Mb_inv = torch.linalg.inv(Mb)

    # ---------------------------------------------------------------- 1 + 2: tile world -> base world
    for t in tiles:
        W, H, i0 = t["W"], t["H"], t["i0"]
        with torch.no_grad():
            td, ta, _ = render(t["splat"], t["c2w"][i0], t["K"][i0], W, H, depth=True)
        vs, us = torch.meshgrid(torch.arange(4, H - 4, 6, device=dev), torch.arange(4, W - 4, 6, device=dev), indexing="ij")
        us, vs = us.reshape(-1).float(), vs.reshape(-1).float()
        ok = ta[vs.long(), us.long(), 0] > 0.9
        us, vs = us[ok], vs[ok]
        zt = td[vs.long(), us.long(), 3]
        # tile frame px -> its crop of the photo -> the whole photo -> base frame px
        Mt = torch.tensor(t["meta"]["pre_to_src"], device=dev, dtype=torch.float32)
        pre = torch.stack([us * t["meta"]["pre_w"] / W, vs * t["meta"]["pre_h"] / H, torch.ones_like(us)], -1)
        full = pre @ Mt.T + torch.tensor(t["box"][:2], device=dev, dtype=torch.float32)
        bp = torch.cat([full, torch.ones_like(full[:, :1])], -1) @ Mb_inv.T
        ub, vb = bp[:, 0] * base["W"] / base["meta"]["pre_w"], bp[:, 1] * base["H"] / base["meta"]["pre_h"]
        inside = (ub > 1) & (ub < base["W"] - 2) & (vb > 1) & (vb < base["H"] - 2)
        us, vs, zt, ub, vb = us[inside], vs[inside], zt[inside], ub[inside], vb[inside]
        grid = torch.stack([(ub + 0.5) / base["W"] * 2 - 1, (vb + 0.5) / base["H"] * 2 - 1], -1)[None, None]
        zb = F.grid_sample(bdepth[None, None], grid, align_corners=False)[0, 0, 0]
        ab = F.grid_sample(balpha[None, None], grid, align_corners=False)[0, 0, 0]
        good = ab > 0.9
        Xt = unproject(us[good], vs[good], zt[good], t["K"][i0], t["c2w"][i0])
        Xb = unproject(ub[good], vb[good], zb[good], base["K"][base["i0"]], base["c2w"][base["i0"]])
        keep = torch.ones(len(Xt), dtype=torch.bool, device=dev)
        for _ in range(4):  # trimmed fit: drop the worst fifth each round (depth edges, hair)
            s, R, tr = umeyama(Xt[keep], Xb[keep])
            err = (s * Xt @ R.T + tr - Xb).norm(dim=1)
            keep = err <= torch.quantile(err, 0.8)
        fit0 = err[keep].mean().item() / base["scale"]
        print(f"{t['name']}: initial fit from {int(keep.sum())} shared points, scale {s.item():.3f}, "
              f"residual {100 * fit0:.2f}% of the scene size")

        # refinement against renders of the base splat, all round the orbit
        dlog, dw, dt = (torch.zeros(1, device=dev, requires_grad=True), torch.zeros(3, device=dev, requires_grad=True),
                        torch.zeros(3, device=dev, requires_grad=True))
        cA = torch.eye(3, device=dev, requires_grad=True)
        cb = torch.zeros(3, device=dev, requires_grad=True)
        opt = torch.optim.Adam([{"params": [dlog], "lr": 1e-3}, {"params": [dw], "lr": 1e-3},
                                {"params": [dt], "lr": 1e-3 * base["scale"]}, {"params": [cA, cb], "lr": 3e-3}])
        h2, w2 = H // 2, W // 2
        K2 = t["K"].clone()
        K2[:, :2] *= 0.5
        small = F.interpolate(t["rgba"].permute(0, 3, 1, 2).float() / 255, (h2, w2), mode="area")  # [n,4,h,w]
        centre = Xb[keep].mean(0)

        def current():
            Rr = rotvec_to_mat(dw + 1e-9) @ R  # rotate about the shared points' centre, not the origin
            ss = s * torch.exp(dlog[0])
            return ss, Rr, (rotvec_to_mat(dw + 1e-9) @ (tr - centre)) * torch.exp(dlog[0]) + centre + dt

        def mismatch(j):
            ss, Rr, tt = current()
            rc, ra, _ = render(base["splat"], move_cam(t["c2w"][j], ss, Rr, tt), K2[j], w2, h2)
            rc = (rc @ cA.T + cb * ra).permute(2, 0, 1)
            tg, tal = small[j, :3] * small[j, 3:4], small[j, 3:4]
            return (rc - tg).abs().mean() + 2.0 * (ra.permute(2, 0, 1) - tal).abs().mean()

        with torch.no_grad():
            before = float(np.mean([mismatch(j).item() for j in range(0, len(t["names"]), 6)]))
        for it in range(500):
            loss = mismatch(int(np.random.randint(len(t["names"]))))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            after = float(np.mean([mismatch(j).item() for j in range(0, len(t["names"]), 6)]))
            ss, Rr, tt = current()
            t["cams"] = torch.stack([move_cam(c, ss, Rr, tt) for c in t["c2w"]])
            t["sim"] = (ss.detach(), Rr.detach(), tt.detach())
            t["fit_pts"] = (us[good][keep], vs[good][keep], (ss * Xt[keep] @ Rr.T + tt).detach())  # frame-0 px, world
            moved = (ss * Xt[keep] @ Rr.T + tt - (s * Xt[keep] @ R.T + tr)).norm(dim=1).mean().item() / base["scale"]
        print(f"{t['name']}: refined on all {len(t['names'])} frames, mismatch {before:.4f} -> {after:.4f}, "
              f"moved {100 * moved:.2f}% of the scene size")
        log["fit"].append(dict(tile=t["name"], points=int(keep.sum()), initial_residual=fit0, mismatch_before=before,
                               mismatch_after=after, moved=moved, scale=ss.item()))

        # cross-fade weights: 0 at a cut edge, 1 once clear of the overlap with the neighbouring tile
        span, (sw, sh_) = t["span"], spec["source"]
        k_src = math.sqrt(abs(Mt[0, 0].item() * Mt[1, 1].item())) * t["meta"]["pre_h"] / H  # photo px per frame px
        rows = torch.arange(H, device=dev).float()
        wgt = torch.ones(H, device=dev)
        a0 = t["rgba"][i0, ..., 3] > 127
        top = torch.where(a0.any(1))[0][0].item()
        for other in tiles:
            if other is t:
                continue
            ob = other["span"]
            # frame row of a photo row in this tile (its frame 0 is a scaled crop starting at box[1])
            def row_of(y):  # photo row -> frame-0 row: undo the crop offset, pre_to_src, and the preprocessing scale
                return ((y - t["box"][1]) - Mt[1, 2].item()) / Mt[1, 1].item() * H / t["meta"]["pre_h"]
            if ob[0] < span[0] < ob[1]:  # a neighbour covers our top edge
                a0_, a1_ = row_of(span[0]), row_of(ob[1])
                wgt = wgt * ((rows - a0_) / (a1_ - a0_)).clamp(0, 1) if span[0] > t["box"][1] else \
                    wgt * ((rows - top) / ((ob[1] - span[0]) / k_src)).clamp(0, 1)
            if ob[0] < span[1] < ob[1]:  # a neighbour covers our bottom edge
                a0_, a1_ = row_of(ob[0]), row_of(span[1])
                wgt = wgt * ((a1_ - rows) / (a1_ - a0_)).clamp(0, 1) if span[1] < t["box"][3] else \
                    wgt * ((H - 1 - rows) / ((span[1] - ob[0]) / k_src)).clamp(0, 1)
        t["wgt"] = wgt[:, None, None]  # [H,1,1]
        print(f"{t['name']}: full weight on {100 * (wgt > 0.99).float().mean().item():.0f}% of the rows")
    (result / "metrics.json").write_text(json.dumps(log, indent=1))

    if a.mode == "composite":
        composite(a, spec, base, tiles, log, result)
        return

    # ---------------------------------------------------------------- 3: one splat from all tiles
    frames = [(ti, j) for ti, t in enumerate(tiles) for j in range(len(t["names"]))]
    train = [f for f in frames if f[1] % 8 != 0]
    test = [f for f in frames if f[1] % 8 == 0]
    for t in tiles:
        t["boxes"] = []
        for j in range(len(t["names"])):
            m = t["rgba"][j, ..., 3] > 127
            ys, xs = torch.where(m.any(1))[0], torch.where(m.any(0))[0]
            t["boxes"].append((ys[0].item(), ys[-1].item() + 1, xs[0].item(), xs[-1].item() + 1) if len(ys) else (0, t["H"], 0, t["W"]))
        t["colA"] = torch.nn.Parameter(torch.eye(3, device=dev).repeat(len(t["names"]), 1, 1))
        t["colb"] = torch.nn.Parameter(torch.zeros(len(t["names"]), 3, device=dev))
    col_opt = torch.optim.Adam([p for t in tiles for p in (t["colA"], t["colb"])], lr=1e-3)
    # The close-ups sit about 3x nearer than the base orbit. Step sizes and the MCMC position noise are in world
    # units, so with the base's scale they are ~3x too coarse for close-up detail: the first merge came out as a
    # haze (92% of splats under 0.5% opacity). Use the scale the tiles were trained at on their own.
    tile_scale = float(np.mean([f["scale"] for f in log["fit"]]))
    scene_scale = base["scale"] * 1.1 * tile_scale
    print(f"training scale {scene_scale:.3f} (base {base['scale'] * 1.1:.3f} x mean tile scale {tile_scale:.3f})")

    # start from the base splat's shape: a thinned copy of its solid splats
    bs = base["splat"]
    # (these MCMC splats are built from many faint splats: a 0.3 opacity cut left 2,598 to start from, and the
    #  merge spent its whole run growing instead of sharpening)
    solid = torch.where(torch.sigmoid(bs["opacities"]) > 0.005)[0]
    pick = solid[torch.randperm(len(solid), device=dev)[:300_000]]
    print(f"starting from {len(pick):,} of the base splat's {len(bs['means']):,} splats")
    N0 = len(pick)
    splats = torch.nn.ParameterDict(dict(
        means=torch.nn.Parameter(bs["means"][pick].clone()),
        scales=torch.nn.Parameter(bs["scales"][pick].clone()),
        quats=torch.nn.Parameter(bs["quats"][pick].clone()),
        opacities=torch.nn.Parameter(torch.logit(torch.full((N0,), 0.5, device=dev))),
        sh0=torch.nn.Parameter(bs["sh0"][pick].clone()),
        shN=torch.nn.Parameter(torch.zeros(N0, 15, 3, device=dev)),
    )).to(dev)
    lrs = dict(means=1.6e-4 * scene_scale, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    opts = {k: torch.optim.Adam([{"params": splats[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.steps))
    strategy = MCMCStrategy(cap_max=a.cap, refine_stop_iter=int(a.steps * 0.8), verbose=False, refine_every=50)
    strategy.check_sanity(splats, opts)
    state = strategy.initialize_state()
    lpips_net = None
    if a.lpips > 0:
        from torchmetrics.functional.image.lpips import _NoTrainLpips
        lpips_net = _NoTrainLpips(net="vgg").to(dev)

    t0 = time.time()
    for step in range(a.steps):
        ti, j = train[np.random.randint(len(train))]
        t = tiles[ti]
        rc, ra, info = render(splats, t["cams"][j], t["K"][j], t["W"], t["H"])
        rc = rc @ t["colA"][j].T + t["colb"][j] * ra
        bk = torch.rand(3, device=dev)
        colors = rc + bk * (1 - ra)
        g = t["rgba"][j].float() / 255
        ga = g[..., 3:4]
        pixels = g[..., :3] * ga + bk * (1 - ga)
        pixels = t["wgt"] * pixels + (1 - t["wgt"]) * colors.detach()  # cross-fade: low weight = follow the splat
        cp, pp = colors.permute(2, 0, 1)[None], pixels.permute(2, 0, 1)[None]
        loss = 0.8 * F.l1_loss(colors, pixels) + 0.2 * (1 - fused_ssim(cp, pp, padding="valid"))
        if lpips_net is not None and step >= 2000:
            y0, y1, x0, x1 = t["boxes"][j]
            sz = 384
            cy = np.random.randint(y0, y1 - sz) if y1 - y0 > sz else (y0 + y1 - sz) // 2
            cx = np.random.randint(x0, x1 - sz) if x1 - x0 > sz else (x0 + x1 - sz) // 2
            cy, cx = max(0, min(cy, t["H"] - sz)), max(0, min(cx, t["W"] - sz))
            loss = loss + a.lpips * lpips_net(cp[..., cy:cy + sz, cx:cx + sz].clamp(0, 1),
                                              pp[..., cy:cy + sz, cx:cx + sz], normalize=True).mean()
        loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean() + 0.01 * torch.exp(splats["scales"]).mean()
        ls = splats["scales"]
        loss = loss + 0.02 * F.relu(ls.max(1).values - ls.median(1).values - math.log(8.0)).mean()
        loss = loss + 0.01 * ((t["colA"][j] - torch.eye(3, device=dev)) ** 2).sum() + 0.01 * (t["colb"][j] ** 2).sum()
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        col_opt.step()
        col_opt.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params=splats, optimizers=opts, state=state, step=step, info=info,
                                    lr=sched.get_last_lr()[0])
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")
        if step % 2000 == 0:
            print(f"[merge] step {step} GS {len(splats['means']):,} {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- held-out frames, per tile
    with torch.no_grad():
        for ti, t in enumerate(tiles):
            rows = []
            for k, (_, j) in enumerate(f for f in test if f[0] == ti):
                rc, ra, _ = render(splats, t["cams"][j], t["K"][j], t["W"], t["H"])
                r = (rc + (1 - ra)).clamp(0, 1).permute(2, 0, 1)
                g = t["rgba"][j].float() / 255
                ga = g[..., 3:4]
                gt = (g[..., :3] * ga + (1 - ga)).permute(2, 0, 1)
                full = (t["wgt"][:, 0, 0] > 0.99)[:, None].expand(t["H"], t["W"])  # rows this tile fully owns
                inner = (ga[..., 0] > 0.95) & (ra[..., 0] > 0.95) & full
                if inner.sum() < 1000:
                    continue
                rcc = colour_fit(r, gt, inner) * ra[..., 0][None] + r * (1 - ra[..., 0][None])
                ys = torch.where(full.any(1))[0]
                sl = (slice(None), slice(ys[0].item(), ys[-1].item() + 1), slice(None))
                rows.append(dict(psnr=(-10 * torch.log10(F.mse_loss(rcc[sl], gt[sl]).clamp_min(1e-10))).item(),
                                 lpips=lpips_net(rcc[sl][None], gt[sl][None], normalize=True).item() if lpips_net else float("nan"),
                                 sharp=sharpness(r, inner) / max(sharpness(gt, inner), 1e-12)))
                if k % 3 == 0:
                    imageio.imwrite(result / "eval" / f"{t['name']}_{t['names'][j].rsplit('.', 1)[0]}.jpg",
                                    (torch.cat([rcc, gt], 2).permute(1, 2, 0) * 255).round().byte().cpu().numpy(), quality=92)
            ev = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "lpips", "sharp")}
            log["eval"].append(dict(tile=t["name"], **ev))
            print(f"[eval] {t['name']}: held-out PSNR {ev['psnr']:.2f} LPIPS {ev['lpips']:.3f} sharpness {ev['sharp']:.2f} of frame")
    log["gaussians"] = len(splats["means"])
    op = torch.sigmoid(splats["opacities"])
    log["visible"] = float((op > 0.05).float().mean())
    print(f"splats: {len(op):,}, {100 * log['visible']:.0f}% above 5% opacity, {100 * (op > 0.5).float().mean().item():.0f}% above 50%")
    log["minutes"] = (time.time() - t0) / 60
    # the same summary shape as the single-orbit trainer, so the sync script can print it
    log["eval"].append(dict(round="final", gaussians=log["gaussians"],
                            all={k: float(np.mean([e[k] for e in log["eval"]])) for k in ("psnr", "lpips", "sharp")}))
    (result / "metrics.json").write_text(json.dumps(log, indent=1))

    with torch.no_grad():
        A = torch.cat([t["colA"] for t in tiles]).mean(0)
        b = torch.cat([t["colb"] for t in tiles]).mean(0)
        sh0 = ((splats["sh0"][:, 0] * C0 + 0.5) @ A.T + b - 0.5) / C0
        m = len(sh0)
        data = torch.cat([splats["means"], sh0, torch.zeros(m, 45, device=dev), splats["opacities"][:, None],
                          splats["scales"], F.normalize(splats["quats"], dim=-1)], 1).float().cpu().numpy()
    ok = np.isfinite(data).all(1)
    data = data[ok]
    props = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(data)}\n"
    head += "".join(f"property float {p}\n" for p in props) + "end_header\n"
    with open(result / "export.ply", "wb") as f:
        f.write(head.encode())
        f.write(data.astype("<f4").tobytes())
    torch.save({"splats": splats.state_dict()}, result / "ckpts" / "final.pt")
    print(f"export: {len(data):,} splats, {log['minutes']:.1f} min")


if __name__ == "__main__":
    main()
