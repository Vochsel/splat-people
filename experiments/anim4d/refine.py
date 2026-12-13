"""Small Curls tests from one fixed 4D render archive. No parent writes."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from face_supervision import edge_loss

FRAMES = 121
MODES = ("control", "detail", "motion")


def sample_plan(steps, seed=73):
    # Same front pair and same two other views for every arm. Withhold every
    # sixth timestamp from every camera during refinement only.
    rng = np.random.default_rng(seed)
    available = [t for t in range(FRAMES) if t % 6]
    starts = [t for t in available if t + 1 in available]
    plan = []
    for _ in range(steps):
        t = int(rng.choice(starts))
        extra = [
            int(rng.integers(1, 24) * FRAMES + rng.choice(available)) for _ in range(2)
        ]
        plan.append(([t, t + 1, *extra], rng.permutation(4).tolist()))
    return plan


def luma(x):
    return 0.299 * x[..., 0, :, :] + 0.587 * x[..., 1, :, :] + 0.114 * x[..., 2, :, :]


def compensation(flow, side):
    # One vector per 8x8 block. Interpolate across boundaries to avoid seams.
    fields = F.interpolate(
        flow.permute(0, 3, 1, 2).float(),
        size=(side, side),
        mode="bilinear",
        align_corners=False,
    )
    y, x = torch.meshgrid(*[torch.arange(side, device=flow.device)] * 2, indexing="ij")
    prev = fields[:, :2]
    uv = (torch.stack((x, y)) + prev + 0.5) * (2 / side) - 1
    grid = uv.permute(0, 2, 3, 1).contiguous()
    reverse = F.grid_sample(fields[:, 2:], grid, align_corners=False)
    valid = (uv.abs() < 1 - 1 / side).all(1) & ((prev + reverse).square().sum(1) < 2.25)
    return grid, valid


def motion_error(rendered, truth, grid, valid):
    # Match the *change* left over after prediction. A blink present in both
    # sequences has zero penalty. Never feed compression errors to the model.
    prev = torch.stack((rendered[0], truth[0]))[None]
    pred = F.grid_sample(prev, grid, align_corners=False)[0]
    residual = torch.stack((rendered[1], truth[1])) - pred
    weight = valid * torch.exp(-residual[1].abs().detach() * 8)
    return ((residual[0] - residual[1]).abs() * weight).sum() / weight.sum().clamp_min(
        1
    )


def zoom_camera(camera, crop):
    x, y, w, h = crop
    K = np.array(camera["K"])
    K[:2, 2] -= [x, y]
    K[:2] *= 2
    return dict(camera, K=K.tolist(), width=int(w * 2), height=int(h * 2))


def patch_loss(rgb, refs, positions):
    # Signed luminance gradients ignore constant complexion and lighting offsets.
    # The reference only affects optimization. Playback uses the exported splats.
    luminance = luma(rgb)
    total = 0
    for target, (x, y, confidence) in zip(refs, positions, strict=True):
        x, y = int(x), int(y)
        delta = luminance[y : y + 160, x : x + 160] - target
        total = total + confidence * (
            delta.diff(dim=0).abs().mean() + delta.diff(dim=1).abs().mean()
        )
    return total / (2 * len(positions))


@torch.no_grad()
def grow(model, optimizer, score, limit=4096):
    # Add capacity near persistent high screen-space gradients. Split the peak
    # alpha between a parent and slightly displaced child to limit brightness jumps.
    ids = score.topk(min(len(model), limit)).indices
    ids = ids[score[ids] > 0]
    if not len(ids):
        return ids
    prob = model.opacity[ids].sigmoid().clamp(1e-5, 1 - 1e-5)
    model.opacity[ids] = torch.logit(1 - (1 - prob).sqrt())
    extra = {k: getattr(model, k)[ids].clone() for k in model.names}
    xyz = extra["xyz"]
    delta = (
        torch.randn_like(xyz)
        * extra["scale"].exp().amin(1, keepdim=True).clamp_max(0.015)
        * 0.2
    )
    model.xyz[ids] -= delta
    xyz += delta
    optimizer.resize(
        model, torch.ones(len(model), device=ids.device, dtype=torch.bool), extra
    )
    return ids


def run(data_root, weights, dest, steps=768, publish=None):
    from cached_batches import planned_cache
    from fast_ssim import fast_ssim
    from fast_training import PerceptualSubset
    from fdanyone.reconstruction import losses, train
    from fdanyone.reconstruction.checkpoint import load_render_model, save_render_model
    from fdanyone.reconstruction.data import TrainingData
    from fdanyone.reconstruction.settings import training_settings

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    data = TrainingData(data_root)
    if len(data.frames) != FRAMES or len(data.cameras) != 24:
        raise ValueError("Unexpected Curls camera grid")
    aux = np.load("/tmp/refine-input.npz", allow_pickle=False)
    refs = torch.as_tensor(aux["patches"], device="cuda").float().div_(255)
    pos = aux["positions"]
    regions = {
        i: [
            [(int(x), int(y), int(w), int(h), p) for x, y, w, h, p in frame]
            for frame in aux[f"cam{i}"]
        ]
        for i in (0, 1, 11)
    }
    x, y, w, h = map(int, aux["motion"])
    grids, valid = compensation(torch.as_tensor(aux["flow"], device="cuda"), w)
    crop = np.s_[..., y : y + h, x : x + w]
    cfg = training_settings({"perceptual_weights": str(weights)})
    cameras = [train.make_camera(c, cfg, "cuda") for c in data.cameras]
    zoom = train.make_camera(zoom_camera(data.cameras[0], aux["face"]), cfg, "cuda")
    plan = sample_plan(steps)
    missing = [mode for mode in MODES if not (dest / mode / "model.npz").is_file()]
    stream = planned_cache(data, plan * len(missing), "cuda")
    if missing:
        first = next(stream)
    summary = {}
    for mode in missing:
        torch.manual_seed(73)
        meta, model = load_render_model("/tmp/curls-80000.npz", "cuda")
        if (
            meta["step"] != 80000
            or meta["cameras"] != data.cameras
            or not np.allclose(meta["times"], data.times)
        ):
            raise ValueError("Snapshot and supervision mismatch")

        def render(cam, t, model=model):
            return train.render(
                model,
                cam,
                float(data.times[t]),
                marginal_threshold=cfg["marginal_threshold"],
            )

        objective = train.make_objective(cfg, "cuda")
        optimizer = train.make_optimizer(model, cfg)
        # Conservative rates for all short forks from a quantized render model.
        for group in optimizer.param_groups:
            group["lr"] *= 0.15 if group["name"] != "xyz" else 0.6
        detail = mode != "control"
        if detail:
            losses.ssim = fast_ssim
            objective.perceptual = PerceptualSubset(objective.perceptual, 2)
        score = torch.zeros(len(model), device="cuda")
        energy = torch.zeros_like(score)
        enabled = (model.sh != 0).any(dim=(1, 2))
        added = 0
        start = time.monotonic()
        for i, (ids, perm) in enumerate(plan):
            pix, actual = first if mode == missing[0] and i == 0 else next(stream)
            assert ids == actual
            t = ids[0]
            optimizer.zero_grad(set_to_none=True)
            views = [render(cameras[j // FRAMES], j % FRAMES) for j in ids]
            rgb = torch.stack([v[0] for v in views])
            alpha = torch.stack([v[1] for v in views])
            loss, _ = objective(
                rgb[perm], alpha[perm], pix[perm, :3], pix[perm, 3:], step=80000 + i
            )
            if detail:
                boxes = [
                    regions[j // FRAMES][j % FRAMES] if j // FRAMES in regions else []
                    for j in ids
                ]
                loss = loss + 0.28 * edge_loss(rgb, pix[:, :3], pix[:, 3:], boxes)
                hd = render(zoom, t)
                loss = loss + 0.18 * patch_loss(hd[0], refs[t], pos[t])
                if mode == "motion":
                    a, b = luma(rgb[:2][crop]), luma(pix[:2, :3][crop])
                    loss = loss + 0.18 * motion_error(a, b, grids[t : t + 1], valid[t])
            loss.backward()
            with torch.no_grad():
                if detail and i < steps // 3:
                    # Rank only points actually contributing to the face/hair crop.
                    rec = views[0][2]
                    if rec is not None:
                        idx, means, _, _ = rec
                        u, v = means.detach()[0].unbind(1)
                        inside = (u > x) & (u < x + w) & (v > y) & (v < y + h)
                        score[idx] += means.grad[0].norm(dim=1) * inside
                    energy.add_(model.sh.grad.square().sum(dim=(1, 2)))
                # Keep existing directional coefficients. Award a bounded set of
                # additional slots using all RGB channels and all active bands.
                model.sh.grad.mul_(enabled[:, None, None])
            optimizer.step()
            if detail and i + 1 == steps // 3:
                candidates = energy.masked_fill(enabled, 0)
                selected = candidates.topk(4096).indices
                enabled[selected] |= candidates[selected] > 0
                cloned = grow(model, optimizer, score)
                added = len(cloned)
                enabled = torch.cat((enabled, enabled[cloned])) if added else enabled
            if i % 128 == 0 or i + 1 == steps:
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite refinement objective")
                print(
                    mode,
                    i + 1,
                    float(loss.detach()),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        result = dest / mode
        result.mkdir(parents=True, exist_ok=True)
        save_render_model(
            result / "model.npz",
            dict(
                meta,
                model={k: v.cpu() for k, v in model.tensors().items()},
                step=80000 + steps,
            ),
        )
        if publish is not None:
            publish(mode, result / "model.npz")
        summary[mode] = {
            "count": len(model),
            "added": added,
            "angular": int((model.sh != 0).any(dim=(1, 2)).sum()),
            "seconds": time.monotonic() - start,
            "steps": steps,
        }
        del optimizer, model, objective
    for mode in MODES:
        result = dest / mode
        meta, trained = load_render_model(result / "model.npz", "cuda")
        if (
            meta["step"] != 80000 + steps
            or meta["cameras"] != data.cameras
            or not np.allclose(meta["times"], data.times)
        ):
            raise ValueError("Reused archive does not match this run")
        if mode not in missing:
            summary[mode] = {
                "count": len(trained),
                "reused": True,
                "steps": steps,
                "angular": int((trained.sh != 0).any(dim=(1, 2)).sum()),
            }
        with torch.no_grad():
            # Evaluate matched closeups for all frames and a second angle.
            import cv2

            for camid in (0, 1):
                view = train.make_camera(
                    zoom_camera(data.cameras[camid], aux["face"]), cfg, "cuda"
                )
                for t in range(FRAMES):
                    image = (
                        train.render(
                            trained,
                            view,
                            float(data.times[t]),
                            marginal_threshold=cfg["marginal_threshold"],
                        )[0]
                        .clamp(0, 1)
                        .mul(255)
                        .round()
                        .byte()
                        .permute(1, 2, 0)
                        .cpu()
                        .numpy()
                    )
                    if not cv2.imwrite(
                        str(result / f"{camid}-{t:03}.png"),
                        image[:, :, ::-1],
                        [cv2.IMWRITE_PNG_COMPRESSION, 1],
                    ):
                        raise OSError("Could not write comparison frame")
        print(summary[mode], flush=True)
        del trained
    return summary
