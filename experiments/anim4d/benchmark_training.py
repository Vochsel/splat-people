"""Paired full-resolution Curls microbenchmark. Never writes training state."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import numpy as np
import torch
from fast_ssim import fast_ssim
from fast_training import BatchGeometry, PerceptualSubset, accelerate_objective
from fdanyone.reconstruction import losses, train
from fdanyone.reconstruction.checkpoint import load_checkpoint
from fdanyone.reconstruction.data import TrainingData


def check_ssim():
    results = []
    for h, w in [(13, 17), (128, 192), (1280, 704)]:
        x = torch.rand(1, 3, h, w, device="cuda", requires_grad=True)
        y = torch.rand_like(x)
        with torch.no_grad():
            x[..., : w // 2] = 0.72
            y[..., : w // 2] = 0.72
        a = losses.ssim(x, y)
        b = fast_ssim(x, y)
        da = torch.autograd.grad(a, x)[0]
        db = torch.autograd.grad(b, x)[0]
        record = {
            "size": [h, w],
            "delta": float((a - b).abs()),
            "rel_grad": float((da - db).norm() / da.norm()),
        }
        print("SSIM validation", record, flush=True)
        results.append(record)
    return results


def run(root, weights):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)
    saved, model = load_checkpoint(root / "curls-100k/checkpoints/latest.pt")
    cfg = dict(saved["config"], perceptual_weights=str(weights))
    report = {
        "device": torch.cuda.get_device_name(),
        "step": saved["step"],
        "points": len(model),
        "modes": {},
    }
    print(report, flush=True)
    del saved
    data = TrainingData(root / "curls-fit/data")
    cameras = [train.make_camera(c, cfg, "cuda") for c in data.cameras]
    ids = np.random.default_rng(73).choice(
        len(data), size=(8, cfg["batch_size"]), replace=False
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        pix = (
            torch.from_numpy(np.stack(list(pool.map(data.pixels, ids.ravel()))))
            .cuda()
            .float()
            .div_(255)
        )
    batches = list(zip(pix.split(cfg["batch_size"]), ids.tolist(), strict=True))
    print("Loaded", len(pix), "image/mask pairs", flush=True)

    def step(batch, share, objective):
        model.zero_grad(set_to_none=True)
        pixels, indices = batch
        batch_model = BatchGeometry(model) if share else model
        views = []
        for idx in indices:
            cam, frame = divmod(idx, len(data.frames))
            views.append(
                train.render(
                    batch_model,
                    cameras[cam],
                    float(data.times[frame]),
                    marginal_threshold=cfg["marginal_threshold"],
                )
            )
        images, alphas, _ = zip(*views)
        loss, _terms = objective(
            torch.stack(images),
            torch.stack(alphas),
            pixels[:, :3],
            pixels[:, 3:],
            step=report["step"],
        )
        loss.backward()
        return loss.detach()

    reference = {}
    stock = losses.ssim
    report["similarity"] = check_ssim()
    for mode, share, layout in [
        ("stock", False, False),
        ("shared", True, False),
        ("nhwc", False, True),
        ("both", True, True),
        ("fused", False, False),
        ("vgg2", False, False),
        ("vgg1", False, False),
    ]:
        objective = train.make_objective(cfg, "cuda")
        if layout:
            accelerate_objective(objective)
        losses.ssim = fast_ssim if mode in ("fused", "vgg2", "vgg1") else stock
        if mode.startswith("vgg"):
            objective.perceptual = PerceptualSubset(objective.perceptual, int(mode[-1]))
        loss = step(batches[0], share, objective)
        if not reference:
            reference = {
                n: p.grad.detach().clone() for n, p in model.named_parameters()
            }
            base_loss = loss
        cosines = {}
        for name, p in model.named_parameters():
            a, b = reference[name].flatten(), p.grad.detach().flatten()
            cosines[name] = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        for batch in batches[1:]:
            step(batch, share, objective)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(4):
            start = time.perf_counter()
            for batch in batches:
                step(batch, share, objective)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start) / len(batches))
        record = {
            "ms": median(times),
            "blocks_ms": times,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "loss": float(loss),
            "loss_diff": float(loss - base_loss),
            "gradient_cosines": cosines,
        }
        print(mode, json.dumps(record), flush=True)
        report["modes"][mode] = record
        del objective
    losses.ssim = stock
    return report
