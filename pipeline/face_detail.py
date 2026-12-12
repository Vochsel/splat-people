"""Refine a completed human reconstruction without touching the original export."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from face_registration import register
from gsplat.rendering import rasterization
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, "/opt/gsplat/examples")
from datasets.colmap import Parser
from train_splat import C0, blur

VOL = Path("/vol")


def load(path):
    raw = path.read_bytes()
    pos = raw.index(b"end_header\n") + 11
    props = [s.split()[-1] for s in raw[:pos].decode().splitlines() if s.startswith("property ")]
    data = np.frombuffer(raw, "<f4", offset=pos).reshape(-1, len(props))
    rest = [i for i, prop in enumerate(props) if prop.startswith("f_rest_")]
    if rest and np.abs(data[:, rest]).max() > 1e-6:
        raise ValueError("Use a degree-zero PLY")
    return data[:, [i for i in range(len(props)) if i not in rest]].copy()


def write(path, data):
    props = [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n"
    header += "".join(f"property float {p}\n" for p in props)
    with path.open("wb") as f:
        f.write((header + "end_header\n").encode())
        data.astype("<f4").tofile(f)


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def pixels(x):
    return (x.detach().clamp(0, 1) * 255).round().byte().cpu().numpy()


def gaussian(x, sigma):
    return blur(x.permute(2, 0, 1)[None], sigma)[0].permute(1, 2, 0)


def align(render, photo, return_flow=False):
    # Small residual distortions after matching the crop and camera. Smooth the flow
    # to keep individual strands and stitches from snapping to the blurry render.
    def grey(img):
        return cv2.cvtColor(pixels(img), cv2.COLOR_RGB2GRAY)

    rgb, alpha = photo[..., :3], photo[..., 3:]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(grey(render), grey(rgb * alpha + 0.72 * (1 - alpha)), None)
    flow = cv2.GaussianBlur(flow, (0, 0), 5)
    print("flow p50/95", np.percentile(np.linalg.norm(flow, axis=2), [50, 95]))
    y, x = np.indices(flow.shape[:2], dtype=np.float32)
    coords = np.stack([x, y], -1) + flow
    aligned = gpu(cv2.remap(photo.cpu().numpy(), coords, None, cv2.INTER_CUBIC))
    return (aligned, coords) if return_flow else aligned


from face_surface import band_loss, seed, training_targets


def main(name, dest, base):
    root = VOL / name
    scene = VOL / base / "scene"
    p = Parser(data_dir=str(scene), factor=1, normalize=True, test_every=8)
    if len(p.image_names) < 9:
        raise ValueError("Insufficient registered cameras for refinement")
    meta = json.loads((root / f"{name}.json").read_text())
    data = load(root / f"{name}.ply")
    # The close-up merge can leave isolated light pixels in dark hair.
    if base != name and len(data) >= 24:
        lum = np.clip(0.5 + C0 * data[:, 3:6], 0, 1)
        cand = np.where((lum.mean(1) > 0.46) & (np.ptp(lum, axis=1) < 0.12))[0]
        _, near = cKDTree(data[:, :3]).query(data[cand, :3], k=24, workers=4)
        drop = cand[np.median(lum.mean(1)[near], axis=1) < 0.34]
        data = np.delete(data, drop, axis=0)
    d = gpu(data)
    xyz, quat = d[:, :3].contiguous(), d[:, 10:].contiguous()
    log_scales, logits = d[:, 7:10].contiguous(), d[:, 6].contiguous()
    original = 0.5 + C0 * d[:, 3:6]
    rgb = original.clone().requires_grad_()
    view = gpu(p.camtoworlds).inverse()

    def camera(i, factor=1):
        c = p.camera_ids[i]
        w, h = p.imsize_dict[c]
        K = gpu(p.Ks_dict[c])
        K[:2] *= factor
        return i, K, round(w * factor), round(h * factor)

    def render(cam):
        i, K, w, h = cam
        rc, ra, _ = rasterization(
            xyz, quat, log_scales.exp(), logits.sigmoid(), rgb, view[i : i + 1], K[None], w, h, packed=False
        )
        return rc[0] + 0.72 * (1 - ra[0]), ra[0]

    a = json.loads((scene / "anchor/front.json").read_text())
    i, K, w, h = camera(p.image_names.index(a["frame"]))
    K = gpu(a["pre_to_src"] + [[0, 0, 1]]) @ gpu(np.diag([a["pre_w"] / w, a["pre_h"] / h, 1])) @ K
    K[0, 1] = K[1, 0] = 0
    photo = gpu(np.array(Image.open(scene / "anchor/front.png"))) / 255
    front = i, K, photo.shape[1], photo.shape[0]
    with torch.no_grad():
        before, alpha = render(front)
        aligned, coords = align(before, photo, return_flow=True)
        src = np.array(Image.open(VOL / "_humanorbit_in" / (base + ".png")).convert("RGB"))
        if src.shape[:2] != tuple(photo.shape[:2]):
            raise ValueError("Original and anchor sizes differ")
        native = gpu(cv2.remap(src, coords, None, cv2.INTER_CUBIC)) / 255
        meta["sourceCamera"] = {
            "K": K.tolist(),
            "view": view[i].tolist(),
            "width": front[2],
            "height": front[3],
        }
        ref = native
        confidence = (alpha > 0.96) & (aligned[..., 3:] > 0.97)
        diff = gaussian(ref - before, 4)
        weight = confidence * torch.exp(-diff.abs().mean(-1, True).square() / 0.012)
        if float(weight.sum()) < 0.4 * float((alpha > 0.96).sum()) or not confidence.any():
            raise ValueError("Insufficient image agreement for facial detail")
        target = before + weight * (ref - before - 0.16 * diff + 0.16 * (ref - gaussian(ref, 1.2)))
        other = training_targets(p, camera, render, len(view), i)
        d = seed(d, view, front, ref, weight, other, meta["height"], render)
        xyz, quat = d[:, :3].contiguous(), d[:, 10:].contiguous()
        log_scales, logits = d[:, 7:10].contiguous(), d[:, 6].contiguous()
        original = 0.5 + C0 * d[:, 3:6]
        rgb = original.clone().requires_grad_()

    groups = [
        {"params": [rgb], "lr": 0.014},
        {"params": [logits.requires_grad_()], "lr": 0.04},
        {"params": [log_scales.requires_grad_()], "lr": 0.009},
    ]
    opt = torch.optim.Adam(groups, eps=1e-10)
    steps = 1650
    for step in range(steps):
        if step == steps * 3 // 4:
            for group in opt.param_groups:
                group["lr"] *= 0.22
        # Three different orbit observations per source-image step.
        cam, goal = (front, target) if step % 4 == 3 else other[(step - step // 4) % len(other)]
        pred, _ = render(cam)
        error = pred - goal.float()
        loss = (
            (error.square() + 1e-5).sqrt().mean()
            + 0.018 * (rgb - original).square().mean()
            + 0.5 * band_loss(error)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            rgb.copy_(original + (rgb - original).clamp(-0.25, 0.25))
    data = d.cpu().numpy().copy()
    data[:, 3:6] = ((rgb.detach() - 0.5) / C0).cpu().numpy()
    data[:, 6] = logits.detach().cpu().numpy()
    data[:, 7:10] = log_scales.detach().cpu().numpy()
    meta.update(splats=len(data), portraitDetail=True)
    data = register(data, meta, photo[..., 3].cpu().numpy(), src.astype("f") / 255)
    xyz = gpu(data[:, :3]).contiguous()
    with torch.no_grad():
        after, _ = render(front)
        mask = confidence & (photo[..., 3:] > 0.98)

        def score(pred):
            err = ((pred - gpu(src) / 255).square() * mask).sum() / (3 * mask.sum()).clamp_min(1)
            return float(-10 * torch.log10(err.clamp_min(1e-10)))

        meta["sourcePSNR"] = [score(before), score(after)]
        print("Original and registered source PSNR", meta["sourcePSNR"])
        if not np.isfinite(meta["sourcePSNR"]).all() or meta["sourcePSNR"][1] < meta["sourcePSNR"][0]:
            raise ValueError("Registration did not improve the source view")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / f"{name}.ply", data)
    (dest / f"{name}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
