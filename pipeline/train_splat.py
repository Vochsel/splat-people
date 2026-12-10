"""Trainer for generated-video scenes (runs on Modal, in the gsplat image).

The recast frames agree on the silhouette but not on the pixels inside it: texture, facial features
and shading slide a few pixels from view to view. Plain 3DGS averages that into blur. This trainer:

  * holds out every 8th frame and scores the person only (PSNR / LPIPS / sharpness ratio)
  * per-frame alignment: at set steps it renders every training frame, measures the optical flow
    render -> frame (RAFT), smooths it, and warps the frame onto the splat's consensus. Training
    continues on the warped frames, so the frames stop fighting each other.
  * MCMC growth up to a fixed cap (default 1.5M Gaussians), started from the proxy-mesh points
  * LPIPS loss on a random crop, so disagreement does not settle into blur
  * per-frame affine colour correction; the splat keeps full SH (view-dependent colour)

    python train_splat.py --scene /vol/x/scene --result /vol/x/gsplat2 --steps 30000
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
from gsplat.strategy import MCMCStrategy  # noqa: E402
from utils import knn, rgb_to_sh  # noqa: E402

dev = "cuda"
C0 = 0.28209479177387814


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--cap", type=int, default=1_000_000)
    p.add_argument("--rounds", default="",
                   help="alignment rounds before the final training, each 'steps:cap': train a quick splat from "
                        "scratch, then warp every frame onto it. '' = no alignment")
    p.add_argument("--flow-sigma", type=float, default=8.0, help="px; the warp only follows smooth sliding")
    p.add_argument("--flow-max", type=float, default=16.0)
    p.add_argument("--lpips", type=float, default=0.1)
    p.add_argument("--test-every", type=int, default=8)
    p.add_argument("--sh-degree", type=int, default=0,
                   help="0 = one colour per Gaussian. Higher degrees let the splat paint each view differently, "
                        "which hides the frames' disagreements as rainbow smears and ghosts from new angles")
    p.add_argument("--band", type=float, default=0.06,
                   help="tolerance of the proxy-silhouette check, as a fraction of the person's size in the frame")
    p.add_argument("--soft-edges", action="store_true",
                   help="frames have a flat known backdrop: in the uncertain band of the cut-out (hair fringe) "
                        "train against the raw frame over that backdrop instead of trusting the matte. "
                        "On a grey backdrop this leaves a grey halo (ho-nora-a): only for a backdrop colour "
                        "that does not occur on the person")
    p.add_argument("--anchor", type=float, default=0.0,
                   help="after the normal training, a detail pass spends this share of its steps on scene/anchor "
                        "(the original front image at full resolution, on the first frame's camera), with depth "
                        "locked to the surface the orbit frames produced; 0 = off")
    p.add_argument("--hd", help="dir of extra high-res views registered onto orbit frames (register_hd.py): "
                   "<view>.png RGBA + <view>.json {frame, frame_to_view}. A detail pass after the normal training "
                   "uses their high frequencies only, where they agree with the splat (SplatSuRe-style split loss)")
    p.add_argument("--hd-share", type=float, default=0.3, help="share of detail-pass steps on the hd views; 0 = "
                   "the same extra steps on the orbit frames only (the control), plus the comparison renders")
    p.add_argument("--hd-sigma", type=float, default=1.5, help="orbit-frame px: frequencies below this blur are "
                   "left to the orbit frames; the hd views only teach what is finer")
    p.add_argument("--hd-weight", type=float, default=2.0, help="weight of the high-frequency L1 on hd steps")
    p.add_argument("--hd-agree", type=float, default=0.08, help="max low-pass colour difference (0-1) for an hd "
                   "pixel to count as agreeing with the splat")
    p.add_argument("--robust", type=float, default=0.0,
                   help="ghost removal: train a quick first splat, then ignore this percentage of person pixels "
                        "that disagree with it most (a limb the video drew somewhere else in a few frames), "
                        "and train again. 0 = off. Tried at 8 on ho2-nora-up: WORSE. The ignored regions lose all "
                        "supervision and fill with smears and coloured blobs, like the eye masks did")
    p.add_argument("--render-to", help="no training: load <result>/ckpts/final.pt, render every frame to this "
                                       "dir as renders.mp4 (on light grey) + alpha/<frame>.png, for the repair pass")
    p.add_argument("--repaired", help="dir from --render-to that now also holds repaired.mp4: train on those "
                                      "frames (with the render alpha) instead of the original frames")
    return p.parse_args()


# ---------------------------------------------------------------- helpers

def sibling(image_path, folder):
    """scene/images/x.jpg -> scene/<folder>/x.png (cut-outs and masks are always png)."""
    return os.path.splitext(image_path.replace("/images/", f"/{folder}/"))[0] + ".png"


def blur(x, sigma):
    """Separable gaussian blur of [B,C,H,W]."""
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def warp(img, flow):
    """img [1,C,H,W], flow [1,2,H,W] px (x,y): out(p) = img(p + flow(p))."""
    _, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing="ij")
    gx = (xs + flow[0, 0] + 0.5) / W * 2 - 1
    gy = (ys + flow[0, 1] + 0.5) / H * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="border", align_corners=False)


def erode(m, r):
    return -F.max_pool2d(-m, 2 * r + 1, 1, r)


LAP = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)


def sharpness(img, mask):
    """Variance of the Laplacian of the grey image inside mask. img [3,H,W], mask [H,W] bool."""
    lap = F.conv2d(img.mean(0)[None, None], LAP.to(img.device), padding=1)[0, 0]
    v = lap[mask]
    return v.var().item() if v.numel() > 100 else float("nan")


def colour_fit(src, dst, mask):
    """Least-squares affine colour src -> dst on mask pixels. src/dst [3,H,W]."""
    s, d = src[:, mask].T, dst[:, mask].T
    if len(s) > 200_000:
        i = torch.randperm(len(s), device=s.device)[:200_000]
        s, d = s[i], d[i]
    X = torch.cat([s, torch.ones_like(s[:, :1])], 1)
    sol = torch.linalg.lstsq(X, d).solution  # [4,3]
    out = torch.einsum("chw,cd->dhw", src, sol[:3]) + sol[3].view(3, 1, 1)
    return out.clamp(0, 1)


# ---------------------------------------------------------------- main

def main():
    a = args_()
    torch.manual_seed(0)
    np.random.seed(0)
    result = Path(a.result)
    (result / "eval").mkdir(parents=True, exist_ok=True)
    (result / "ckpts").mkdir(exist_ok=True)

    parser = Parser(data_dir=a.scene, factor=1, normalize=True, test_every=a.test_every)
    scene_scale = parser.scene_scale * 1.1
    n = len(parser.image_names)
    sizes = {parser.imsize_dict[c] for c in parser.camera_ids}
    assert len(sizes) == 1, f"mixed image sizes: {sizes}"
    W, H = sizes.pop()
    c2w = torch.from_numpy(parser.camtoworlds).float().to(dev)
    w2c = torch.linalg.inv(c2w)
    Ks = torch.from_numpy(np.stack([parser.Ks_dict[c] for c in parser.camera_ids])).float().to(dev)

    print(f"loading {n} frames {W}x{H}")
    orig = torch.empty(n, H, W, 4, dtype=torch.uint8)
    for i, pth in enumerate(parser.image_paths):
        im = imageio.imread(sibling(pth, "rgba"))
        assert im.shape == (H, W, 4), (pth, im.shape)
        orig[i] = torch.from_numpy(im)
    orig = orig.to(dev)
    target = orig.clone()  # what we train on; replaced by aligned frames
    # regions that give no training signal (eyes in non-frontal views: the gaze follows the camera)
    ignore = torch.zeros(n, H, W, dtype=torch.bool, device=dev)
    n_ign = 0
    for i, pth in enumerate(parser.image_paths):
        ip = sibling(pth, "ignore")
        if os.path.exists(ip):
            ignore[i] = torch.from_numpy(imageio.imread(ip) > 127).to(dev)
            n_ign += 1
    print(f"{n_ign} frames have an ignore mask")
    # soft edges: where the matte is unsure (hair fringe), the raw frame over its flat backdrop is the target
    band = raw = bgc = None
    if a.soft_edges:
        raw = torch.empty(n, H, W, 3, dtype=torch.uint8, device=dev)
        band = torch.zeros(n, H, W, dtype=torch.bool, device=dev)
        bgc = torch.zeros(n, 3, device=dev)
        r = max(2, round(0.004 * max(H, W)))
        for i, pth in enumerate(parser.image_paths):
            raw[i] = torch.from_numpy(imageio.imread(pth)[..., :3]).to(dev)
            al = (orig[i, ..., 3].float() / 255)[None, None]
            maybe = F.max_pool2d((al > 0.02).float(), 2 * r + 1, 1, r)
            sure = -F.max_pool2d(-(al > 0.98).float(), 2 * r + 1, 1, r)
            band[i] = ((maybe - sure) > 0.5)[0, 0]
            far = F.max_pool2d((al > 0.02).float(), 8 * r + 1, 1, 4 * r)[0, 0] < 0.5
            bgc[i] = (raw[i][far].float() / 255).median(0).values
        print(f"soft edges: band is {100 * band.float().mean().item():.1f}% of pixels; backdrop "
              f"{[round(v, 3) for v in bgc.mean(0).tolist()]} (spread {bgc.std(0).mean().item():.4f})")

    # anchor: the original front image at full resolution on the first frame's camera
    anchor = None
    adir = Path(a.scene) / "anchor"
    if a.anchor > 0 and (adir / "front.json").exists():
        meta = json.loads((adir / "front.json").read_text())
        im = torch.from_numpy(imageio.imread(adir / "front.png")).to(dev)  # RGBA cut-out, source resolution
        i0 = parser.image_names.index(meta["frame"])
        M = np.array(meta["pre_to_src"] + [[0, 0, 1]], dtype=np.float64)  # preprocessed-image px -> source px
        S = np.diag([meta["pre_w"] / W, meta["pre_h"] / H, 1.0])          # training px -> preprocessed px
        Ka = M @ S @ Ks[i0].double().cpu().numpy()
        Ka[0, 1] = Ka[1, 0] = 0.0
        anchor = dict(img=im, K=torch.from_numpy(Ka).float().to(dev)[None], w2c=w2c[i0:i0 + 1],
                      W=im.shape[1], H=im.shape[0], pos=c2w[i0, :3, 3])
        ys, xs = torch.where((im[..., 3] > 127).any(1))[0], torch.where((im[..., 3] > 127).any(0))[0]
        anchor["box"] = (ys[0].item(), ys[-1].item() + 1, xs[0].item(), xs[-1].item() + 1)
        print(f"anchor: {anchor['W']}x{anchor['H']} on the camera of {meta['frame']}, {100 * a.anchor:.0f}% of steps")

    # hd views: extra high-res images (other angles) on the cameras of the orbit frames they match
    hd = []
    if a.hd:
        for jp in sorted(Path(a.hd).glob("*.json")):
            meta = json.loads(jp.read_text())
            if meta["frame"] not in parser.image_names:
                print(f"hd: {jp.stem} matched {meta['frame']}, which the camera solve dropped; skipped")
                continue
            im = torch.from_numpy(imageio.imread(jp.with_suffix(".png"))).to(dev)
            cands = []
            # the mirror-image angle too (a 3/4 view from the left and from the right have the same outline)
            mir = {"frame": f"{(81 - int(meta['frame'][:3])) % 81:03d}.jpg", "frame_to_view": meta["frame_to_view"]}
            for c in [meta] + meta.get("candidates", []) + [mir]:
                if c["frame"] not in parser.image_names:
                    continue
                ic = parser.image_names.index(c["frame"])
                Ac = np.array(c["frame_to_view"] + [[0, 0, 1]], dtype=np.float64)
                Kc = Ac @ Ks[ic].double().cpu().numpy()
                Kc[0, 1] = Kc[1, 0] = 0.0
                cands.append((c["frame"], torch.from_numpy(Kc).float().to(dev)[None], w2c[ic:ic + 1].clone()))
            i0 = parser.image_names.index(meta["frame"])
            Av = np.array(meta["frame_to_view"] + [[0, 0, 1]], dtype=np.float64)
            v = dict(name=jp.stem, img=im, K=cands[0][1], w2c=cands[0][2], cands=cands,
                     W=im.shape[1], H=im.shape[0], pos=c2w[i0, :3, 3], k=float(np.linalg.norm(Av[:2, 0])))
            ys, xs = torch.where((im[..., 3] > 127).any(1))[0], torch.where((im[..., 3] > 127).any(0))[0]
            v["box"] = (ys[0].item(), ys[-1].item() + 1, xs[0].item(), xs[-1].item() + 1)
            hd.append(v)
            print(f"hd: {jp.stem} {v['W']}x{v['H']} on the camera of {meta['frame']}, {v['k']:.2f} view px per frame px")

    # proxy silhouette check: a limb the video drew well outside the proxy silhouette, or a hole well inside it,
    # contradicts the cameras; those regions give no training signal (frizz and cloth within the band stay)
    n_bad, fracs = 0, []
    for i, pth in enumerate(parser.image_paths):
        pp = sibling(pth, "proxy_mask")
        if not os.path.exists(pp):
            continue
        pm = (torch.from_numpy(imageio.imread(pp)).to(dev) > 127).float()[None, None]
        person = (orig[i, ..., 3] > 127).float()[None, None]
        k = int(a.band * math.sqrt(max(pm.sum().item(), 1.0))) | 1
        grown = F.max_pool2d(pm, 2 * k + 1, 1, k)
        shrunk = -F.max_pool2d(-pm, 2 * k + 1, 1, k)
        wrong = (person * (1 - grown) + (1 - person) * shrunk) > 0.5
        if wrong.sum() > 200:
            wrong = F.max_pool2d(wrong.float(), 2 * (k // 2) + 1, 1, k // 2)[0, 0] > 0.5
            ignore[i] |= wrong
            n_bad += 1
            fracs.append(wrong.sum().item() / max(person.sum().item(), 1.0))
            if n_bad % 12 == 1 and n_bad < 80:
                vis = orig[i, ..., :3].float() / 255
                vis = torch.where(wrong[..., None], 0.5 * vis + 0.5 * torch.tensor([1.0, 0, 0], device=dev), vis)
                vis = torch.where((grown - shrunk)[0, 0][..., None] > 0.5, vis, vis * 0.85)
                imageio.imwrite(result / "eval" / f"mismatch_{parser.image_names[i].rsplit('.', 1)[0]}.jpg",
                                (vis[::2, ::2] * 255).byte().cpu().numpy(), quality=85)
    if fracs:
        print(f"proxy check: {n_bad} of {n} frames disagree with the proxy silhouette; "
              f"ignored area is {100 * float(np.mean(fracs)):.1f}% of the person on average in those frames")
    idx = np.arange(n)
    test_idx = idx[idx % a.test_every == 0]
    train_idx = idx[idx % a.test_every != 0]
    print(f"{len(train_idx)} train / {len(test_idx)} held-out frames, scene scale {scene_scale:.3f}")

    # person bounding box per frame (for LPIPS crops and eval crops)
    boxes = []
    for i in range(n):
        m = orig[i, ..., 3] > 127
        ys, xs = torch.where(m.any(1))[0], torch.where(m.any(0))[0]
        boxes.append((ys[0].item(), ys[-1].item() + 1, xs[0].item(), xs[-1].item() + 1) if len(ys) else (0, H, 0, W))

    # --- splats (MCMC settings, as gsplat's `mcmc` preset); rebuilt from the mesh points for every round ---
    pts = torch.from_numpy(parser.points).float()
    rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
    d = torch.sqrt((knn(pts, 4)[:, 1:] ** 2).mean(-1))
    N0 = len(pts)
    splats = opts = None

    def init_splats():
        nonlocal splats, opts
        sh = torch.zeros(N0, 16, 3)  # higher bands stay zero (and untrained) above --sh-degree
        sh[:, 0] = rgb_to_sh(rgbs)
        lrs = dict(means=1.6e-4 * scene_scale, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
        splats = torch.nn.ParameterDict(dict(
            means=torch.nn.Parameter(pts.clone()),
            scales=torch.nn.Parameter(torch.log(d * 0.1)[:, None].repeat(1, 3)),
            quats=torch.nn.Parameter(torch.rand(N0, 4)),
            opacities=torch.nn.Parameter(torch.logit(torch.full((N0,), 0.5))),
            sh0=torch.nn.Parameter(sh[:, :1]),
            shN=torch.nn.Parameter(sh[:, 1:]),
        )).to(dev)
        opts = {k: torch.optim.Adam([{"params": splats[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}

    # per-frame affine colour (identity at start)
    col_A = torch.nn.Parameter(torch.eye(3, device=dev).repeat(n, 1, 1))
    col_b = torch.nn.Parameter(torch.zeros(n, 3, device=dev))
    col_opt = torch.optim.Adam([col_A, col_b], lr=1e-3)

    lpips_net = None
    if a.lpips > 0:
        from torchmetrics.functional.image.lpips import _NoTrainLpips
        lpips_net = _NoTrainLpips(net="vgg").to(dev)

    def render(i, sh_degree=None, cam=None, depth=False):
        sh_degree = a.sh_degree if sh_degree is None else min(sh_degree, a.sh_degree)
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)
        vm, K, w, h = (w2c[i:i + 1], Ks[i:i + 1], W, H) if cam is None else (cam["w2c"], cam["K"], cam["W"], cam["H"])
        rc, ra, info = rasterization(
            means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]), colors=colors,
            viewmats=vm, Ks=K, width=w, height=h,
            sh_degree=sh_degree, packed=False, rasterize_mode="classic",
            render_mode="RGB+ED" if depth else "RGB")
        return rc[0], ra[0], info  # [H,W,3] premultiplied (+ expected depth as a 4th channel), [H,W,1]

    # --- optical flow ---
    raft = None

    def get_raft():
        nonlocal raft
        if raft is None:
            from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
            raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
        return raft

    @torch.no_grad()
    def flow_to_frame(i, use_colour=True):
        """Smoothed flow (px) from the render of frame i to the original frame i, and the render."""
        rc, ra, _ = render(i)
        if use_colour:
            rc = rc @ col_A[i].T + col_b[i] * ra
        grey = 0.5
        r = (rc + grey * (1 - ra)).clamp(0, 1).permute(2, 0, 1)[None]
        g = orig[i].float() / 255
        ga = g[..., 3:4]
        gt = (g[..., :3] * ga + grey * (1 - ga)).permute(2, 0, 1)[None]
        # RAFT's correlation volume grows with the square of the pixel count: above ~1 MP, measure at half size
        s = 2 if W * H > 1.2e6 else 1
        h8, w8 = -(-H // s // 8) * 8, -(-W // s // 8) * 8  # RAFT needs sizes divisible by 8
        rs, gs = (F.interpolate(x, (H // s, W // s), mode="area") if s > 1 else x for x in (r, gt))
        pad = (0, w8 - W // s, 0, h8 - H // s)
        rp, gp = F.pad(rs, pad, mode="replicate"), F.pad(gs, pad, mode="replicate")
        fl = get_raft()(rp * 2 - 1, gp * 2 - 1, num_flow_updates=16)[-1][..., :H // s, :W // s]
        back = get_raft()(gp * 2 - 1, rp * 2 - 1, num_flow_updates=16)[-1][..., :H // s, :W // s]
        if s > 1:
            fl, back = (F.interpolate(x, (H, W), mode="bilinear") * s for x in (fl, back))
        # trust flow only on the person and where forward and backward flow agree (textureless or
        # blurred regions give made-up flow); elsewhere it is filled in from trusted neighbours
        m = (torch.maximum(ra[..., 0], ga[..., 0])[None, None] > 0.5).float()
        ok = ((fl + warp(back, fl)).norm(dim=1, keepdim=True) < 1.5).float() * m
        fl = blur(fl * ok, a.flow_sigma) / (blur(ok, a.flow_sigma) + 0.1) * blur(m, 4.0)
        mag = fl.norm(dim=1, keepdim=True)
        fl = fl * (mag.clamp(max=a.flow_max) / mag.clamp_min(1e-6))
        return fl, rc, ra

    @torch.no_grad()
    def align(step):
        t0, mags = time.time(), []
        for i in train_idx:
            fl, _, ra = flow_to_frame(i)
            w = warp(orig[i].float().permute(2, 0, 1)[None], fl)
            target[i] = w[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8)
            on = orig[i, ..., 3] > 127
            mags.append(fl.norm(dim=1)[0][on].float().mean().item())
        mags = np.array(mags)
        s = dict(step=step, mean_px=float(mags.mean()), p95_px=float(np.percentile(mags, 95)), max_px=float(mags.max()))
        print(f"[align round {step}] frame-to-consensus slide: mean {s['mean_px']:.2f}px, p95 {s['p95_px']:.2f}px, "
              f"worst frame {s['max_px']:.2f}px ({time.time() - t0:.0f}s)")
        return s

    @torch.no_grad()
    def evaluate(step, save=False):
        rows = []
        for k, i in enumerate(test_idx):
            fl, rc, ra = flow_to_frame(i, use_colour=False)
            r = (rc + (1 - ra)).clamp(0, 1).permute(2, 0, 1)  # on white
            g = orig[i].float() / 255
            ga = g[..., 3:4]
            gt = (g[..., :3] * ga + (1 - ga)).permute(2, 0, 1)
            gw = warp(orig[i].float().permute(2, 0, 1)[None], fl)[0] / 255  # frame aligned to the render
            gta = gw[:3] * gw[3:4] + (1 - gw[3:4])
            y0, y1, x0, x1 = boxes[i]
            sl = (slice(None), slice(y0, y1), slice(x0, x1))
            inner = erode(((ga[..., 0] > 0.95) & (ra[..., 0] > 0.95)).float()[None, None], 4)[0, 0] > 0.5
            am = ra[..., 0][None]  # colour-correct the person only, not the white backdrop

            def cc(ref):
                return colour_fit(r, ref, inner) * am + r * (1 - am) if inner.sum() > 1000 else r
            rcc = cc(gt)

            def psnr(x, y):
                return (-10 * torch.log10(F.mse_loss(x[sl], y[sl]).clamp_min(1e-10))).item()

            def lp(x, y):
                if lpips_net is None:
                    return float("nan")
                return lpips_net(x[sl][None], y[sl][None], normalize=True).item()
            rows.append(dict(
                frame=parser.image_names[i], pos=i / n,
                psnr=psnr(rcc, gt), lpips=lp(rcc, gt),
                psnr_aligned=psnr(cc(gta), gta),
                lpips_aligned=lp(rcc, gta),
                sharp=sharpness(r, inner) / max(sharpness(gt, inner), 1e-12),
                slide_px=fl.norm(dim=1)[0][ga[..., 0] > 0.5].mean().item()))
            if save and k % max(1, len(test_idx) // 6) == 0:
                pair = torch.cat([rcc[sl], gt[sl]], 2).permute(1, 2, 0)
                imageio.imwrite(result / "eval" / f"{step:06d}_{parser.image_names[i].rsplit('.', 1)[0]}.jpg",
                                (pair * 255).round().byte().cpu().numpy(), quality=92)
        keys = ["psnr", "lpips", "psnr_aligned", "lpips_aligned", "sharp", "slide_px"]
        out = {"step": step, "gaussians": len(splats["means"])}
        for name, sel in (("all", lambda r: True), ("head", lambda r: r["pos"] < 0.42), ("body", lambda r: r["pos"] > 0.58)):
            sub = [r for r in rows if sel(r)]
            if sub:
                out[name] = {k: float(np.nanmean([r[k] for r in sub])) for k in keys}
        o = out["all"]
        print(f"[eval @ {step}] {out['gaussians']:,} GS | held-out PSNR {o['psnr']:.2f} LPIPS {o['lpips']:.3f} | "
              f"aligned PSNR {o['psnr_aligned']:.2f} LPIPS {o['lpips_aligned']:.3f} | "
              f"sharpness {o['sharp']:.2f} of frame | slide {o['slide_px']:.2f}px")
        return out

    GREY = 0.8
    if a.render_to:  # repair pass, step 1: what the trained splat looks like from every camera
        rdir = Path(a.render_to)
        (rdir / "alpha").mkdir(parents=True, exist_ok=True)
        ck = torch.load(result / "ckpts" / "final.pt", map_location=dev)
        splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in ck["splats"].items()}).to(dev)
        A, b = ck["col_A"][train_idx].mean(0).to(dev), ck["col_b"][train_idx].mean(0).to(dev)
        wr = imageio.get_writer(rdir / "renders.mp4", fps=24, codec="libx264", macro_block_size=1,
                                ffmpeg_params=["-crf", "8", "-pix_fmt", "yuv420p"])
        with torch.no_grad():
            for i in range(n):
                rc, ra, _ = render(i)
                rc = rc @ A.T + b * ra
                wr.append_data(((rc + GREY * (1 - ra)).clamp(0, 1) * 255).round().byte().cpu().numpy())
                imageio.imwrite(rdir / "alpha" / parser.image_names[i],
                                (ra[..., 0].clamp(0, 1) * 255).round().byte().cpu().numpy())
        wr.close()
        print(f"rendered {n} frames -> {rdir}")
        return
    if a.repaired:  # repair pass, step 3: train on the repaired renders
        rdir = Path(a.repaired)
        rd = imageio.get_reader(rdir / "repaired.mp4")
        k = -1
        for k, fr in enumerate(rd):
            if k >= n:
                break
            t = torch.from_numpy(fr[..., :3]).to(dev)
            if t.shape[:2] != (H, W):
                t = F.interpolate(t.permute(2, 0, 1)[None].float(), (H, W), mode="area")[0].permute(1, 2, 0).round().byte()
            al = torch.from_numpy(imageio.imread(rdir / "alpha" / parser.image_names[k])).to(dev)
            # un-composite from the grey backdrop so the usual random-background training applies
            af = (al.float() / 255)[..., None]
            rgb = ((t.float() / 255 - GREY * (1 - af)) / af.clamp_min(0.05)).clamp(0, 1)
            target[k] = torch.cat([(rgb * 255).round().byte(), al[..., None]], -1)
        assert k + 1 >= n, f"repaired video has {k + 1} frames, scene has {n}"
        print(f"training on {n} repaired frames from {rdir}")

    # --- train ---
    log = {"args": vars(a), "align": [], "eval": []}
    t_all = time.time()

    def fit(steps, cap, tag, detail=None):
        """detail=None: train from scratch on the orbit frames.
        detail=reference depth at the anchor camera: continue from the current splat and add the anchor image,
        with its detail held on the surface the orbit frames agreed on (a single view cannot place depth itself)."""
        if detail is None:
            init_splats()
            # more splats than the frames have pixels to pin down turn into needles and haze
            cap = min(cap, int(1.5 * W * H))
        else:
            for g in opts["means"].param_groups:
                g["lr"] = 0.25 * 1.6e-4 * scene_scale  # the shape is settled: refine, do not rebuild
        sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / steps))
        # MCMC grows 5% per refinement: from a small set of starting points, refine twice as often to reach the cap
        strategy = MCMCStrategy(cap_max=cap, refine_stop_iter=int(steps * 0.8), verbose=False,
                                refine_every=50 if N0 < 100_000 else 100)
        strategy.check_sanity(splats, opts)
        state = strategy.initialize_state()
        t0 = time.time()
        for step in range(steps):
            i = int(np.random.choice(train_idx))
            on_anchor = detail is not None and np.random.rand() < a.anchor
            bk = torch.rand(3, device=dev)
            geo = 0.0
            if on_anchor:  # the true front image: no colour correction, so the splat takes its colours
                rc, ra, info = render(i, sh_degree=a.sh_degree, cam=anchor, depth=True)
                rc, dep = rc[..., :3], rc[..., 3]
                colors = rc + bk * (1 - ra)
                g = anchor["img"].float() / 255
                ga = g[..., 3:4]
                pixels = g[..., :3] * ga + bk * (1 - ga)
                # 1. the surface seen from the front stays where the orbit frames put it
                dref, dok = detail
                geo = 5.0 * (dep - dref).abs()[dok].mean() / scene_scale
                # 2. splats on that front surface must be thin along the viewing ray: detail painted from one
                #    view otherwise stretches into depth (sunken eyes, embroidery floating off the dress)
                m2, z = info["means2d"][0], info["depths"][0]
                u, v = m2[:, 0].round().long(), m2[:, 1].round().long()
                vis = (info["radii"][0].reshape(len(z), -1) > 0).all(-1) & (u >= 0) & (u < anchor["W"]) & (v >= 0) & (v < anchor["H"])
                front = vis.clone()
                front[vis] = z[vis] <= dref[v[vis], u[vis]] + 0.01 * scene_scale
                if front.any():
                    q = F.normalize(splats["quats"][front], dim=-1)
                    w_, x_, y_, z_ = q.unbind(-1)
                    R = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_),
                                     2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_),
                                     2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)],
                                    -1).reshape(-1, 3, 3)
                    d = F.normalize(splats["means"][front] - anchor["pos"], dim=-1)
                    along = ((torch.einsum("nij,ni->nj", R, d) * torch.exp(splats["scales"][front])) ** 2).sum(-1).sqrt()
                    geo = geo + 2.0 * F.relu(along - 0.0015 * scene_scale).mean() / scene_scale
            else:
                rc, ra, info = render(i, sh_degree=min(step // 1000, 3))
                rc = rc @ col_A[i].T + col_b[i] * ra
                colors = rc + bk * (1 - ra)
                g = target[i].float() / 255
                ga = g[..., 3:4]
                pixels = g[..., :3] * ga + bk * (1 - ga)
                if band is not None:  # hair fringe: raw frame over its own backdrop, no matte involved
                    bm = band[i][..., None]
                    colors = torch.where(bm, rc + bgc[i] * (1 - ra), colors)
                    pixels = torch.where(bm, raw[i].float() / 255, pixels)
                pixels = torch.where(ignore[i][..., None], colors.detach(), pixels)
            cp, pp = colors.permute(2, 0, 1)[None], pixels.permute(2, 0, 1)[None]
            loss = 0.8 * F.l1_loss(colors, pixels) + 0.2 * (1 - fused_ssim(cp, pp, padding="valid"))
            if lpips_net is not None and step >= 2000:
                y0, y1, x0, x1 = anchor["box"] if on_anchor else boxes[i]
                hh, ww = colors.shape[:2]
                sz = 384
                cy = np.random.randint(y0, y1 - sz) if y1 - y0 > sz else (y0 + y1 - sz) // 2
                cx = np.random.randint(x0, x1 - sz) if x1 - x0 > sz else (x0 + x1 - sz) // 2
                cy, cx = max(0, min(cy, hh - sz)), max(0, min(cx, ww - sz))
                loss = loss + a.lpips * lpips_net(cp[..., cy:cy + sz, cx:cx + sz].clamp(0, 1),
                                                  pp[..., cy:cy + sz, cx:cx + sz], normalize=True).mean()
            loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean() + 0.01 * torch.exp(splats["scales"]).mean()
            # no needles: penalise splats more than 8x longer than they are thick
            ls = splats["scales"]
            loss = loss + 0.02 * F.relu(ls.max(1).values - ls.median(1).values - math.log(8.0)).mean()
            loss = loss + 0.01 * ((col_A[i] - torch.eye(3, device=dev)) ** 2).sum() + 0.01 * (col_b[i] ** 2).sum()
            loss = loss + geo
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
                print(f"[{tag}] step {step} GS {len(splats['means']):,} {time.time() - t0:.0f}s", flush=True)

    def refine_pose(v, K0, w2c0, iters=300, s=4):
        """Camera of a generated view: a rotation, translation and focal tweak on the matched frame's camera,
        fitted (splat frozen) on the silhouette and the low-passed colours at 1/s resolution, coarse to fine."""
        Ws, Hs = v["W"] // s, v["H"] // s
        g = v["img"].float() / 255
        g = F.interpolate(g.permute(2, 0, 1)[None], (Hs, Ws), mode="area")
        tm, tg = g[:, 3:4], g[:, :3] * g[:, 3:4] + (1 - g[:, 3:4])
        rv = torch.zeros(3, device=dev, requires_grad=True)
        tv = torch.zeros(3, device=dev, requires_grad=True)
        lf = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.Adam([{"params": [rv], "lr": 2e-3}, {"params": [tv], "lr": 2e-3 * scene_scale},
                                {"params": [lf], "lr": 3e-3}])
        sp = {k: x.detach() for k, x in splats.items()}
        colors = torch.cat([sp["sh0"], sp["shN"]], 1)
        Kd = K0.clone()
        Kd[:, :2] /= s
        fmask = torch.zeros(1, 3, 3, device=dev)
        fmask[0, 0, 0] = fmask[0, 1, 1] = 1.0
        loss_v = None
        for it in range(iters):
            sig = 6.0 * (1 - it / iters) + 1.0
            z = torch.zeros((), device=dev)
            sk = torch.stack([torch.stack([z, -rv[2], rv[1]]), torch.stack([rv[2], z, -rv[0]]),
                              torch.stack([-rv[1], rv[0], z])])
            D = torch.cat([torch.cat([torch.linalg.matrix_exp(sk), tv[:, None]], 1),
                           torch.tensor([[0.0, 0, 0, 1]], device=dev)], 0)
            vm = D[None] @ w2c0
            K = Kd + (torch.exp(lf) - 1) * Kd * fmask  # focal only: fx, fy scale, principal point stays
            rc, ra, _ = rasterization(means=sp["means"], quats=sp["quats"], scales=torch.exp(sp["scales"]),
                                      opacities=torch.sigmoid(sp["opacities"]), colors=colors, viewmats=vm, Ks=K,
                                      width=Ws, height=Hs, sh_degree=0, packed=False, rasterize_mode="classic")
            ra_, rw = ra.permute(0, 3, 1, 2), (rc + (1 - ra)).permute(0, 3, 1, 2)
            loss = (blur(ra_, sig) - blur(tm, sig)).abs().mean() + 0.5 * (blur(rw, sig) - blur(tg, sig)).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_v = loss.item()
        with torch.no_grad():
            K = K0.clone()
            K[:, 0, 0] *= torch.exp(lf)
            K[:, 1, 1] *= torch.exp(lf)
        return loss_v, K, vm.detach()

    @torch.no_grad()
    def flow_hd(rc, ra, rgb, alpha, k):
        """Smoothed flow (view px) from the render at a view's camera to the view; as flow_to_frame."""
        Hv, Wv = rc.shape[:2]
        grey = 0.5
        r = (rc + grey * (1 - ra)).clamp(0, 1).permute(2, 0, 1)[None]
        gt = (rgb * alpha + grey * (1 - alpha)).permute(2, 0, 1)[None]
        s = max(1, round(math.sqrt(Wv * Hv / 1.0e6)))
        h8, w8 = -(-Hv // s // 8) * 8, -(-Wv // s // 8) * 8
        rs, gs = (F.interpolate(x, (Hv // s, Wv // s), mode="area") for x in (r, gt))
        pad = (0, w8 - Wv // s, 0, h8 - Hv // s)
        rp, gp = F.pad(rs, pad, mode="replicate"), F.pad(gs, pad, mode="replicate")
        fl = get_raft()(rp * 2 - 1, gp * 2 - 1, num_flow_updates=16)[-1][..., :Hv // s, :Wv // s]
        back = get_raft()(gp * 2 - 1, rp * 2 - 1, num_flow_updates=16)[-1][..., :Hv // s, :Wv // s]
        fl, back = (F.interpolate(x, (Hv, Wv), mode="bilinear") * s for x in (fl, back))
        m = (torch.maximum(ra[..., 0], alpha[..., 0])[None, None] > 0.5).float()
        ok = ((fl + warp(back, fl)).norm(dim=1, keepdim=True) < 1.5 * s).float() * m
        sig = a.flow_sigma * k
        fl = blur(fl * ok, sig) / (blur(ok, sig) + 0.1) * blur(m, 4.0 * k)
        mag = fl.norm(dim=1, keepdim=True)
        return fl * (mag.clamp(max=3 * a.flow_max * k) / mag.clamp_min(1e-6))

    def fit_hd(steps, cap):
        """Detail pass on the hd views. Orbit frames keep supervising everything as before; an hd step only teaches
        the high frequencies (image minus its blur at the orbit's resolution), and only where the low-passed view
        agrees with the low-passed render: where the generated view drew the arm or hair somewhere else, it has no
        say, so it cannot ghost. The surface stays where the orbit frames put it (depth held, splats thin along
        the ray), as in the front-anchor pass."""
        for g in opts["means"].param_groups:
            g["lr"] = 0.25 * 1.6e-4 * scene_scale
        sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / steps))
        strategy = MCMCStrategy(cap_max=cap, refine_stop_iter=int(steps * 0.8), verbose=False, refine_every=100)
        strategy.check_sanity(splats, opts)
        state = strategy.initialize_state()
        for v in hd:  # where each view's camera really is, then a smooth warp for what a camera cannot explain
            best = None
            for frame, Kc, wc in v["cands"]:
                l, K2, w2 = refine_pose(v, Kc, wc)
                print(f"hd: {v['name']} from {frame}: pose loss {l:.4f}")
                if best is None or l < best[0]:
                    best = (l, K2, w2, frame)
            v["K"], v["w2c"] = best[1], best[2]
            v["pos"] = torch.linalg.inv(best[2][0])[:3, 3]
            v["frame"] = best[3]
            print(f"hd: {v['name']} -> pose from {best[3]} (loss {best[0]:.4f})")
        with torch.no_grad():  # per view: reference depth, and the view's colours fitted to the splat's (low-pass)
            for v in hd:
                rc, ra, _ = render(0, cam=v, depth=True)
                v["dref"], v["dok"] = rc[..., 3].clone(), ra[..., 0] > 0.9
                v["sigma"] = a.hd_sigma * v["k"]
                g = v["img"].float() / 255
                inner = (g[..., 3] > 0.95) & v["dok"]
                lo_r = blur(rc[..., :3].permute(2, 0, 1)[None], v["sigma"])[0]
                lo_g = blur(g[..., :3].permute(2, 0, 1)[None], v["sigma"])[0]
                if inner.sum() > 1000:  # affine fit on the low-passed images, applied to the full view
                    sol = torch.linalg.lstsq(torch.cat([lo_g[:, inner].T, torch.ones_like(lo_g[:1, inner].T)], 1),
                                             lo_r[:, inner].T).solution
                    v["rgb"] = (torch.einsum("chw,cd->dhw", g[..., :3].permute(2, 0, 1), sol[:3])
                                + sol[3].view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0)
                else:
                    v["rgb"] = g[..., :3]
                v["alpha"] = g[..., 3:4]
                # non-rigid leftovers (the generated body is a little wider, the arm hangs a little further out):
                # smoothed RAFT flow render -> view, the view warped onto the splat's shape
                fl = flow_hd(rc[..., :3], ra, v["rgb"], v["alpha"], v["k"])
                rgba = warp(torch.cat([v["rgb"], v["alpha"]], -1).permute(2, 0, 1)[None], fl)[0].permute(1, 2, 0)
                v["rgb"], v["alpha"] = rgba[..., :3], rgba[..., 3:4]
                v["flow_px"] = fl.norm(dim=1)[0][ra[..., 0] > 0.5].mean().item()
                print(f"hd: {v['name']} warped onto the splat, mean flow {v['flow_px']:.1f} view px")
        t0 = time.time()
        agree_log = {v["name"]: [] for v in hd}
        for step in range(steps):
            i = int(np.random.choice(train_idx))
            on_hd = np.random.rand() < a.hd_share
            bk = torch.rand(3, device=dev)
            geo = 0.0
            if on_hd:
                v = hd[np.random.randint(len(hd))]
                rc, ra, info = render(i, sh_degree=a.sh_degree, cam=v, depth=True)
                rc, dep = rc[..., :3], rc[..., 3]
                cp = (rc + bk * (1 - ra)).permute(2, 0, 1)[None]
                pp = (v["rgb"] * v["alpha"] + bk * (1 - v["alpha"])).permute(2, 0, 1)[None]
                lo_c, lo_p = blur(cp, v["sigma"]), blur(pp, v["sigma"])
                with torch.no_grad():
                    agree = ((lo_c - lo_p).abs().mean(1)[0] < a.hd_agree) & (ra[..., 0] > 0.9) & (v["alpha"][..., 0] > 0.9)
                    agree = erode(agree.float()[None, None], max(1, round(v["sigma"])))[0, 0] > 0.5
                    agree_log[v["name"]].append(agree.sum().item() / max((v["alpha"][..., 0] > 0.9).sum().item(), 1))
                hp_c, hp_p = (cp - lo_c)[0], (pp - lo_p)[0]
                m = agree[None].expand_as(hp_c)
                loss = a.hd_weight * (hp_c[m] - hp_p[m]).abs().mean() if m.any() else 0.0 * hp_c.sum()
                dref, dok = v["dref"], v["dok"]
                geo = 5.0 * (dep - dref).abs()[dok].mean() / scene_scale
            else:
                rc, ra, info = render(i, sh_degree=a.sh_degree)
                rc = rc @ col_A[i].T + col_b[i] * ra
                colors = rc + bk * (1 - ra)
                g = target[i].float() / 255
                ga = g[..., 3:4]
                pixels = g[..., :3] * ga + bk * (1 - ga)
                pixels = torch.where(ignore[i][..., None], colors.detach(), pixels)
                cp, pp = colors.permute(2, 0, 1)[None], pixels.permute(2, 0, 1)[None]
                loss = 0.8 * F.l1_loss(colors, pixels) + 0.2 * (1 - fused_ssim(cp, pp, padding="valid"))
                if lpips_net is not None:
                    y0, y1, x0, x1 = boxes[i]
                    sz = 384
                    cy = np.random.randint(y0, y1 - sz) if y1 - y0 > sz else (y0 + y1 - sz) // 2
                    cx = np.random.randint(x0, x1 - sz) if x1 - x0 > sz else (x0 + x1 - sz) // 2
                    cy, cx = max(0, min(cy, H - sz)), max(0, min(cx, W - sz))
                    loss = loss + a.lpips * lpips_net(cp[..., cy:cy + sz, cx:cx + sz].clamp(0, 1),
                                                      pp[..., cy:cy + sz, cx:cx + sz], normalize=True).mean()
            loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean() + 0.01 * torch.exp(splats["scales"]).mean()
            ls = splats["scales"]
            loss = loss + 0.02 * F.relu(ls.max(1).values - ls.median(1).values - math.log(8.0)).mean()
            loss = loss + geo
            loss.backward()
            for o in opts.values():
                o.step()
                o.zero_grad(set_to_none=True)
            col_opt.zero_grad(set_to_none=True)
            sched.step()
            strategy.step_post_backward(params=splats, optimizers=opts, state=state, step=step, info=info,
                                        lr=sched.get_last_lr()[0])
            if step % 2000 == 0:
                print(f"[hd] step {step} GS {len(splats['means']):,} {time.time() - t0:.0f}s", flush=True)
        log["hd_agree"] = {k: float(np.mean(x)) if x else None for k, x in agree_log.items()}
        print("hd: share of each view's person pixels that agreed:", {k: round(v, 2) for k, v in log["hd_agree"].items() if v is not None})

    def render_hd(tag):
        """The splat from each hd view's camera at the view's resolution, next to the view: for eyeballing detail."""
        out = result / "hd_renders"
        out.mkdir(exist_ok=True)
        with torch.no_grad():
            for v in hd + ([anchor] if anchor is not None else []):
                rc, ra, _ = render(0, cam=v)
                r = (rc[..., :3] + (1 - ra)).clamp(0, 1)
                g = v["img"].float() / 255
                gt = g[..., :3] * g[..., 3:4] + (1 - g[..., 3:4])
                y0, y1, x0, x1 = v["box"]
                pair = torch.cat([r[y0:y1, x0:x1], gt[y0:y1, x0:x1]], 1)
                nm = v.get("name", "front")
                imageio.imwrite(out / f"{tag}_{nm}.jpg", (pair * 255).round().byte().cpu().numpy(), quality=93)

    rounds = [tuple(int(v) for v in r.split(":")) for r in a.rounds.split(",") if r]
    for k, (rs, rcap) in enumerate(rounds):
        fit(rs, rcap, f"round {k + 1}")
        ev = evaluate(rs, save=True)
        ev["round"] = k + 1
        log["eval"].append(ev)
        log["align"].append(align(k + 1))
        (result / "metrics.json").write_text(json.dumps(log, indent=1))
    if a.robust > 0:
        fit(max(3000, a.steps // 2), a.cap, "first pass")
        with torch.no_grad():
            errs = []
            for i in train_idx:
                rc, ra, _ = render(i)
                rc = rc @ col_A[i].T + col_b[i] * ra
                g = orig[i].float() / 255
                ga = g[..., 3:4]
                e = ((rc + (1 - ra)) - (g[..., :3] * ga + (1 - ga))).abs().mean(-1)
                errs.append(blur(e[None, None], 5.0)[0, 0])
            person = torch.cat([errs[k][orig[i, ..., 3] > 127][::7] for k, i in enumerate(train_idx)])
            thr = max(0.05, torch.quantile(person[torch.randperm(len(person), device=dev)[:2_000_000]],
                                           1 - a.robust / 100).item())
            hit = 0
            for k, i in enumerate(train_idx):
                bad = F.max_pool2d((errs[k] > thr).float()[None, None], 13, 1, 6)[0, 0] > 0.5
                ignore[i] |= bad
                hit += bad.any().item()
            del errs
        print(f"robust: ignoring pixels that miss the first splat by more than {thr:.3f} "
              f"({a.robust:g}% of the person); {hit} of {len(train_idx)} frames affected")
    fit(a.steps, a.cap, "final")
    if anchor is not None:
        with torch.no_grad():  # where the orbit-only splat puts the front surface, seen from the anchor camera
            rc, ra, _ = render(0, cam=anchor, depth=True)
            dref, dok = rc[..., 3].clone(), ra[..., 0] > 0.9
        n1 = len(splats["means"])
        fit(max(3000, a.steps // 2), int(n1 * 1.6), "detail", detail=(dref, dok))
        print(f"detail pass: {n1:,} -> {len(splats['means']):,} splats, front image held on the orbit's surface")
    if hd:
        n1 = len(splats["means"])  # share 0 = the same extra steps on the orbit only: the fair control
        fit_hd(max(3000, a.steps // 2), int(n1 * 1.6))
        print(f"hd pass: {n1:,} -> {len(splats['means']):,} splats")
        render_hd("final")
    ev = evaluate(a.steps + 1, save=True)
    ev["round"] = "final"
    log["eval"].append(ev)
    log["minutes"] = (time.time() - t_all) / 60
    (result / "metrics.json").write_text(json.dumps(log, indent=1))

    # --- export: standard 3DGS ply with full SH; fold the average colour correction into the splat ---
    with torch.no_grad():
        A, b = col_A[train_idx].mean(0), col_b[train_idx].mean(0)
        if anchor is not None:
            A, b = torch.eye(3, device=dev), torch.zeros(3, device=dev)
        sh0 = ((splats["sh0"][:, 0] * C0 + 0.5) @ A.T + b - 0.5) / C0
        shN = splats["shN"] @ A.T
        m = len(sh0)
        data = torch.cat([splats["means"], sh0, shN.transpose(1, 2).reshape(m, -1), splats["opacities"][:, None],
                          splats["scales"], F.normalize(splats["quats"], dim=-1)], 1).float().cpu().numpy()
    ok = np.isfinite(data).all(1)
    data = data[ok]
    props = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    assert data.shape[1] == len(props), data.shape
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(data)}\n"
    head += "".join(f"property float {p}\n" for p in props) + "end_header\n"
    with open(result / "export.ply", "wb") as f:
        f.write(head.encode())
        f.write(data.astype("<f4").tobytes())
    torch.save({"splats": splats.state_dict(), "col_A": col_A.detach().cpu(), "col_b": col_b.detach().cpu()},
               result / "ckpts" / "final.pt")
    print(f"export: {len(data):,} splats ({(~ok).sum()} non-finite dropped), {log['minutes']:.1f} min")


if __name__ == "__main__":
    main()
