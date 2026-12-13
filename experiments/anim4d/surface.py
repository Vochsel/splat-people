"""Refine a native 4D model using depth-seeded, short-lived Gaussians."""

import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from refine import compensation, luma, motion_error

VIEWS = (0, 1, 11)
GUARD = (2, 10, 12, 13, 23)
FRAMES = 121


def crop_camera(camera, crop, scale=1):
    x, y, w, h = crop
    k = np.array(camera["K"], dtype=float)
    k[:2, 2] -= [x, y]
    k[:2] *= scale
    return dict(camera, K=k.tolist(), width=int(w * scale), height=int(h * scale))


def plan(steps, full=False, views=VIEWS):
    rng = np.random.default_rng(314)
    avail = [i for i in range(FRAMES) if full or i % 6]
    adjacent = [i for i in avail if i + 1 in avail]
    for i in range(steps):
        cam = views[i % len(views)]
        t = int(rng.choice(adjacent))
        # Keep other cameras represented, especially at the cheek boundary.
        yield [
            (cam, t),
            (cam, t + 1),
            (int(rng.choice([c for c in views if c != cam])), int(rng.choice(avail))),
            (int(rng.choice(GUARD)), int(rng.choice(avail))),
        ]


def lift(uv, depth, k, view):
    xy = (uv - k[:2, 2]) / k.diagonal()[:2]
    points = torch.cat([xy, torch.ones_like(xy[:, :1])], -1) * depth
    return (points - view[:3, 3]) @ view[:3, :3]


class Depth:
    """Use precisely the splat ordering and weights that RGB rendering uses."""

    def __init__(self, model, cam):
        self.model = model
        self.cam = cam

    def evaluate(self, *args, **kwargs):
        xyz, cov, _, op, ids = self.model.evaluate(*args, **kwargs)
        z = xyz @ self.cam.view[2, :3] + self.cam.view[2, 3]
        return xyz, cov, z[:, None].expand(-1, 3).contiguous(), op, ids


def band(x):
    return x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


def texture_loss(rgb, ref, weight):
    # Match signed detail and local contrast. A flat, low-error patch
    # still pays a penalty if a real highlight or lid edge is missing.
    a, b = band(luma(rgb)[:, None]), band(luma(ref)[:, None])
    amp = lambda v: (F.avg_pool2d(v.square(), 7, 1, 3) + 1e-6).sqrt()
    diff = (a - b).abs() + 0.6 * (amp(a) - amp(b)).abs()
    return (diff * weight).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def seed(model, cameras, times, images, masks, render, fields=None, n=480, full=False):
    from fdanyone.reconstruction.gaussian import Gaussians
    from scene_flow import estimate, oriented

    xyzs, colors, ticks, velocities = [], [], [], []
    for c in masks:
        cam = cameras[c]
        for t, ts in enumerate(times):
            if not full and not t % 6:
                continue
            target = images[c, t][:3].float() / 255
            rgb, alpha, _ = render(model, cam, t)
            depth = render(Depth(model, cam), cam, t)[0][0] / alpha[0].clamp_min(0.1)
            # Favor disagreement with the current fit and target edges.
            err = (target - rgb).abs().mean(0)
            hf = band(luma(target)[None])[0].abs()
            score = masks[c][t, 0] * (err + hf + 0.008) * (alpha[0] > 0.97)
            ids = torch.multinomial(
                score.flatten(), n if c < 24 else 224, replacement=False
            )
            y, x = ids // cam.width, ids % cam.width
            z = depth[y, x, None]
            # Give new samples a small initial visibility advantage.
            uv = torch.stack([x, y], 1).float() + 0.5
            xyzs.append(lift(uv, z - 0.014, cam.k, cam.view))
            if fields:
                velocities.append(
                    estimate(
                        xyzs[-1],
                        c,
                        t,
                        cameras,
                        fields,
                        masks,
                        1 / (times[1] - times[0]),
                        full=full,
                    )
                )
            colors.append(target[:, y, x].T)
            ticks.append(torch.full_like(z, float(ts)))
    xyz = torch.cat(xyzs)
    ticks = torch.cat(ticks)
    ident = xyz.new_tensor([1, 0, 0, 0]).expand(len(xyz), 4)
    one = torch.ones_like(ticks)
    extra = {
        "xyz": xyz,
        "time": ticks,
        "scale": torch.full_like(xyz, math.log(0.007)),
        "time_scale": one * math.log(0.056),
        "left": ident,
        "right": ident,
        "dc": (torch.cat(colors)[:, None] - 0.5) / 0.28209479,
        "sh": xyz.new_zeros((len(xyz), 15, 3)),
        "opacity": one * (-1.65),
    }
    if velocities:
        velocity = torch.cat(velocities)
        extra["left"], extra["right"], extra["time_scale"] = oriented(velocity)
        print(
            "Velocity quantiles",
            torch.quantile(
                velocity.norm(dim=1), velocity.new_tensor([0.1, 0.5, 0.9])
            ).tolist(),
            flush=True,
        )
    return Gaussians(
        {k: torch.cat([v, extra[k]]) for k, v in model.tensors().items()}, model.degree
    )


def run(
    data_root,
    weights,
    snapshot,
    guide,
    dest,
    commit,
    steps=3600,
    moving=False,
    between=None,
    upper=None,
):
    from concurrent.futures import ThreadPoolExecutor

    from fast_ssim import fast_ssim
    from fdanyone.reconstruction import losses, train
    from fdanyone.reconstruction.checkpoint import load_render_model, save_render_model
    from fdanyone.reconstruction.data import TrainingData
    from fdanyone.reconstruction.settings import training_settings

    torch.manual_seed(314)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    data = TrainingData(data_root)
    meta, base = load_render_model(snapshot, "cuda")
    if (
        meta["step"] != 100000
        or meta["cameras"] != data.cameras
        or not np.allclose(meta["times"], data.times)
    ):
        raise ValueError("Expected the matched 100k Curls snapshot")
    cfg = training_settings({"perceptual_weights": str(weights)})
    aux = np.load(guide, allow_pickle=False)
    x, y, w, h = map(int, aux["face"])
    cameras = [
        train.make_camera(crop_camera(c, aux["face"]), cfg, "cuda")
        for c in data.cameras
    ]
    views = VIEWS if upper is None else VIEWS + (12, 13, 23)
    masks = {
        c: torch.as_tensor(aux[f"mask{c}"], device="cuda")[:, None].float() / 255
        for c in views
    }
    flows = {
        c: compensation(torch.as_tensor(aux[f"flow{c}"], device="cuda"), w)
        for c in views
    }
    full = between is not None
    if full:
        guides = {}
        middle = {}
        with np.load(between, allow_pickle=False) as pairs:
            for side in (1, 11):
                guides[side] = (
                    torch.as_tensor(pairs[f"guide{side}"], device="cuda")
                    .permute(0, 3, 1, 2)
                    .float()
                    .div_(255)
                )
                raw = midpoint(data.cameras[0], data.cameras[side])
                middle[side] = train.make_camera(
                    crop_camera(raw, aux["face"]), cfg, "cuda"
                )
    if upper:
        with np.load(upper, allow_pickle=False) as pairs:
            for j, yaw in enumerate((0, 15, -15, 30, -30)):
                key = 24 + j
                guides[key] = (
                    torch.as_tensor(pairs[f"guide{yaw}"], device="cuda")
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255
                )
                camera = train.make_camera(
                    json.loads(str(pairs[f"pose{yaw}"])), cfg, "cuda"
                )
                middle[key] = camera
                cameras.append(camera)
                masks[key] = guides[key][:, 3:]
    images = {}

    def read(key):
        c, t = key
        return torch.from_numpy(
            data.pixels(c * FRAMES + t)[:, y : y + h, x : x + w].copy()
        )

    keys = [(c, t) for c in VIEWS + GUARD for t in range(FRAMES) if full or t % 6]
    with ThreadPoolExecutor(max_workers=24) as pool:
        for block in range(0, len(keys), 96):
            part = keys[block : block + 96]
            for key, im in zip(part, pool.map(read, part), strict=True):
                images[key] = im.to("cuda", non_blocking=True)

    def render(model, camera, t):
        return train.render(
            model,
            camera,
            float(data.times[t]),
            marginal_threshold=cfg["marginal_threshold"],
        )

    if upper:
        for c in range(24, 29):
            for t in range(FRAMES):
                images[c, t] = guides[c][t] * 255
    print("Cached", len(images), flush=True)
    fields = (
        {
            c: torch.as_tensor(aux[f"flow{c}"], device="cuda")
            .permute(0, 3, 1, 2)
            .float()
            for c in views
        }
        if moving
        else None
    )
    model = seed(
        base,
        cameras,
        data.times,
        images,
        masks,
        render,
        fields,
        n=480 if upper else 768 if full else 480,
        full=full,
    )
    print("Native additions", len(model) - len(base), flush=True)
    losses.ssim = fast_ssim
    objective = train.make_objective(cfg, "cuda")
    opt = train.make_optimizer(model, cfg)
    lr = {
        "xyz": 0.00024,
        "scale": 0.005,
        "time": 0.0003,
        "time_scale": 0.004,
        "left": 0.002,
        "right": 0.002,
        "dc": 0.009,
        "sh": 0.0018,
        "opacity": 0.037,
    }
    start = time.monotonic()
    for i, keys in enumerate(plan(steps, full, views)):
        for group in opt.param_groups:
            group["lr"] = lr[group["name"]] * (
                0.2 + 0.8 * min(1, (steps - i) / (0.35 * steps))
            )
        opt.zero_grad(set_to_none=True)
        refs = torch.stack([images[k] for k in keys]).float() / 255
        items = [render(model, cameras[c], t) for c, t in keys]
        rgb = torch.stack([v[0] for v in items])
        alpha = torch.stack([v[1] for v in items])
        loss, _ = objective(rgb, alpha, refs[:, :3], refs[:, 3:], step=100000 + i)
        weights_roi = torch.stack([masks[c][t] for c, t in keys[:3]])
        loss = loss + 0.65 * texture_loss(rgb[:3], refs[:3, :3], weights_roi)
        loss = loss + 0.28 * ((rgb[:3] - refs[:3, :3]).abs() * weights_roi).sum() / (
            3 * weights_roi.sum().clamp_min(1)
        )
        c, t = keys[0]
        grid, valid = flows[c]
        loss = loss + 0.08 * motion_error(
            luma(rgb[:2]),
            luma(refs[:2, :3]),
            grid[t : t + 1],
            valid[t] * masks[c][t + 1, 0],
        )
        if full:
            # A weak calibrated midpoint cue. Both neighbors must support
            # the target. Use only masked color and local structure.
            side = 1 if i % 2 else 11
            if upper:
                side = (24, 25, 26, 27, 28, 1, 11)[i % 7]
            t = keys[i % 2][1] if i % 4 < 2 else keys[2][1]
            mid = render(model, middle[side], t)[0][None]
            guide = guides[side][t : t + 1]
            valid = guide[:, 3:]
            target = guide[:, :3]
            loss = loss + 0.38 * ((mid - target).abs() * valid).sum() / (
                3 * valid.sum().clamp_min(1)
            )
            loss = loss + 0.24 * texture_loss(mid, target, valid)
            if upper:
                # Match structure on the trusted interior with all VGG features.
                blend = valid.sqrt() * mid + (1 - valid.sqrt()) * target
                loss = loss + 0.22 * objective.perceptual(blend, target)
        loss.backward()
        # GaussianAdam freezes entries with exactly zero gradient, including moments.
        for p in model.parameters():
            p.grad[: len(base)].zero_()
        opt.step()
        if i % 200 == 0 or i + 1 == steps:
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            print(
                "surface",
                i + 1,
                float(loss.detach()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if (i + 1) in (1200, steps):
            path = dest / f"surface-{i + 1}.npz"
            save_render_model(
                path,
                dict(
                    meta,
                    step=100000 + i + 1,
                    model={k: v.cpu() for k, v in model.tensors().items()},
                ),
            )
            commit()
    del model, opt, objective
    _, tuned = load_render_model(path, "cuda")
    export(base, tuned, meta, cfg, aux["face"], render, dest, commit, full, upper)


def midpoint(a, b, fraction=0.5):
    # Interpolate the rotations on SO(3). The orbit keeps its pivot fixed,
    # so interpolate its camera-space position instead of the optical centers.
    l, r = np.array(a["w2c"]), np.array(b["w2c"])
    pose = l * (1 - fraction) + r * fraction
    u, _, vt = np.linalg.svd(pose[:3, :3])
    pose[:3, :3] = u @ vt
    return dict(a, w2c=pose.tolist())


@torch.no_grad()
def export(base, tuned, meta, cfg, crop, render, dest, commit, sweep=False, upper=None):
    import subprocess

    from fdanyone.reconstruction import train

    cams = meta["cameras"]
    modes = [*VIEWS, 15]
    if sweep:
        modes.append("sweep")
    if upper:
        with np.load(upper, allow_pickle=False) as pairs:
            levels = {a: json.loads(str(pairs[f"pose{a}"])) for a in (0, -30, 30)}
        modes.extend([12, "free"])
    for c in modes:
        raw = midpoint(cams[0], cams[1]) if c in (15, "sweep", "free") else cams[c]
        camera = train.make_camera(crop_camera(raw, crop, 2), cfg, "cuda")
        path = dest / f"pair-{c}.mp4"
        args = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x640",
            "-framerate",
            "18",
            "-i",
            "-",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            "-threads",
            "4",
            str(path),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as p:
            for t in range(FRAMES):
                if c == "sweep":
                    f = math.sin(2 * math.pi * t / (FRAMES - 1))
                    raw = midpoint(cams[0], cams[1 if f >= 0 else 11], abs(f))
                    camera = train.make_camera(crop_camera(raw, crop, 2), cfg, "cuda")
                if c == "free":
                    f = math.sin(2 * math.pi * t / (FRAMES - 1))
                    raw = midpoint(levels[0], levels[30 if f >= 0 else -30], abs(f))
                    camera = train.make_camera(
                        crop_camera(raw, (0, 0, 320, 320), 2), cfg, "cuda"
                    )
                row = torch.cat(
                    [render(model, camera, t)[0] for model in (base, tuned)], dim=2
                )
                p.stdin.write(
                    row.permute(1, 2, 0)
                    .clamp(0, 1)
                    .mul(255)
                    .round()
                    .byte()
                    .cpu()
                    .numpy()
                    .tobytes()
                )
        if p.returncode:
            raise RuntimeError(f"ffmpeg error {p.returncode}")
        commit()
        print("Wrote", path, flush=True)
