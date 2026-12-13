"""Offline diagnostic. Reproject generated camera residuals on the actual 4D surface.

This requires access to the full camera dataset. The standalone render archive
contains only the learned SH and geometry. Its contents are never changed.
"""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch.nn.functional import grid_sample

from fdanyone.reconstruction.checkpoint import load_render_model
from fdanyone.reconstruction.rasterizer import Camera, render


class WithDepth:
    def __init__(self, model, cam):
        self.model = model
        self.cam = cam

    def evaluate(self, *args, **kwargs):
        xyz, cov, rgb, opacity, ids = self.model.evaluate(*args, **kwargs)
        z = xyz @ self.cam.view[2, :3] + self.cam.view[2, 3]
        return xyz, cov, torch.cat([rgb, z[:, None]], 1), opacity, ids


def raster(model, cam, t, threshold):
    rgba, a, _ = render(WithDepth(model, cam), cam, t, marginal_threshold=threshold)
    return rgba[:3], a, rgba[3:] / a.clamp_min(1e-5)


def camera_at(cameras, frame, count, pitch):
    # The rig is centered at the mean horizontal translation of the two rings.
    centers = np.linalg.inv([c["w2c"] for c in cameras])[:, :3, 3]
    center = centers.mean(0)
    center[1] = 1.395
    u = np.clip((frame / (count - 1) - .06) / .88, 0, 1)
    yaw = 2 * np.pi * u*u * (3 - 2*u)
    offset = np.array([-np.sin(yaw), np.tan(np.deg2rad(pitch)), np.cos(yaw)])
    position = center + 2.8 * offset
    direction = -offset / np.linalg.norm(offset)
    right = np.cross(direction, [0, 1, 0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(direction, right), direction], 1)
    pose[:3, 3] = position
    cfg = dict(cameras[0], width=864, height=1080, w2c=np.linalg.inv(pose).tolist(),
               K=[[3990, 0, 432], [0, 3990, 540], [0, 0, 1]])
    return cfg, yaw * 6 / np.pi


def observed(root, cam, frame):
    def load(folder, mode):
        path = root / folder / cam / f"{frame:06d}.png"
        arr = cv2.imread(str(path), mode)
        if arr is None:
            raise FileNotFoundError(path)
        return arr
    return load("images", cv2.IMREAD_COLOR), load("fmasks", cv2.IMREAD_GRAYSCALE)


def neighbors(yaw, pitch):
    for ring, pitch_i in enumerate((-6, 18)):
        for j in (int(yaw), int(yaw) + 1):
            weight = max(0, 1 - abs(yaw-j)) ** 2 * np.exp(-.5 * ((pitch-pitch_i)/11)**2)
            if weight >= 1e-4:
                yield ring*12 + j%12, float(weight)


def frames(folder, records, times, pitch):
    # Overlap remote PNG reads with rasterization. Bound the queue to eight frames.
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=16) as pool:
        queue = []
        for frame in range(len(times)):
            dest, yaw = camera_at(records, frame, len(times), pitch)
            jobs = [(i, w, pool.submit(observed, folder / "data", records[i]["name"], frame))
                    for i, w in neighbors(yaw, pitch)]
            queue.append((frame, dest, jobs))
            if len(queue) >= 8:
                yield queue.pop(0)
        yield from queue


def tracked_face(image, depth, cam, frame, payload):
    """Composite a depth-gated source face into this camera, only near the front."""
    from gsplat import rasterization
    info, points = payload
    count = info["samples"]
    offset = frame*(12 + 10*count)
    origin = np.frombuffer(points, "<f4", 3, offset)
    view = cam.center.cpu().numpy() - origin
    weight = np.clip((view[2]/np.linalg.norm(view)-.64)/.18, 0, 1)
    if weight <= 0:
        return image
    xyz = np.frombuffer(points, "<f2", count*3, offset+12).reshape(-1, 3) + origin
    color = np.frombuffer(points, "u1", count*4, offset+12+count*6).reshape(-1, 4)
    xyz = torch.tensor(xyz, device="cuda")
    color = torch.tensor(color, device="cuda").float() / 255
    rotation = torch.zeros((count, 4), device="cuda")
    rotation[:, 0] = 1
    projected, alpha, _ = rasterization(
        means=xyz, quats=rotation, scales=torch.full_like(xyz, info["sigma"]),
        opacities=color[:, 3].contiguous(), colors=color[:, :3].contiguous(),
        viewmats=cam.view[None], Ks=cam.k[None], width=cam.width, height=cam.height,
        render_mode="RGB+ED", packed=False)
    z = projected[0, :, :, 3]
    blend = float(weight) * ((depth - z + .24)/.16).clamp(0, 1)
    return image * (1 - blend * alpha[0, :, :, 0]) + blend * projected[0, :, :, :3].permute(2, 0, 1)


@torch.no_grad()
def run(folder, pitch=2.0, extra=None):
    folder = Path(folder)
    meta, model = load_render_model(folder / "checkpoints/latest.npz", "cuda")
    if extra:
        scene, weights, face = extra
        if scene["step"] != meta["step"] or len(weights) != len(model):
            raise ValueError("Viewer weights and render archive differ")
        factor = torch.tensor(np.frombuffer(weights, "u1"), device="cuda").float()/255
        model.opacity.copy_(torch.logit(model.opacity.sigmoid() * factor[:, None], eps=1e-7))
    config = meta["config"]
    threshold = config["marginal_threshold"]
    print("Residual input step", meta["step"], flush=True)

    def camera(c):
        return Camera(c, "cuda", **{k: config[k] for k in ("near", "far", "space_scale", "image_scale")})

    records = meta["cameras"]
    cameras = [camera(c) for c in records]
    times = meta["times"]
    if len(records) != 24 or len(times) != 121 or config["image_scale"] != 1:
        raise ValueError("Expected the Curls camera grid")
    y, x = torch.meshgrid(torch.arange(1080, device="cuda"), torch.arange(864, device="cuda"), indexing="ij")
    pixels = torch.stack([x + .5, y + .5, torch.ones_like(x)], -1)
    output = Path("/tmp/appearance.mp4")
    with av.open(str(output), "w") as file:
        stream = file.add_stream("libx264", rate=Fraction(meta["fps"]))
        stream.width, stream.height = 864, 1080
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "13", "preset": "veryfast"}
        for frame, dest, jobs in frames(folder, records, times, pitch):
            t = times[frame]
            target = camera(dest)
            base, alpha, z = raster(model, target, t, threshold)
            rays = pixels @ target.k.inverse().T @ target.view[:3, :3]
            world = rays * z.permute(1, 2, 0) + target.center
            total = torch.zeros_like(alpha)
            residual = torch.zeros_like(base)
            coverage = torch.zeros_like(alpha)
            for i, weight, job in jobs:
                cam = cameras[i]
                image, matte = job.result()
                rgb = torch.as_tensor(image, device="cuda", dtype=torch.float32).flip(2).permute(2, 0, 1)/255
                mask = torch.as_tensor(matte, device="cuda", dtype=torch.float32)[None]/255
                pred, a, d = raster(model, cam, t, threshold)
                # The 4D surface determines where each calibrated camera sees a
                # point. Gate occluded regions by depth, coverage and angle.
                points = world @ cam.view[:3, :3].T + cam.view[:3, 3]
                proj = points @ cam.k.T
                grid = proj[..., :2]/proj[..., 2:].clamp_min(.01)
                grid = grid * grid.new_tensor([2/cam.width, 2/cam.height]) - 1
                attrs = torch.cat([rgb - pred/a.clamp_min(.05), a, d, mask], 0)
                data = grid_sample(attrs[None], grid[None], align_corners=False)[0]
                dr, a0, d0, m0 = data.split([3, 1, 1, 1], dim=0)
                visibility = torch.exp(-((d0 - points[..., 2])/.42)**2) * a0
                # Projected masks suppress ghost points away from silhouettes.
                coverage = torch.maximum(coverage, m0)
                w = weight * visibility * m0
                total += w
                residual += w * dr
            correction = residual / (total + .055)
            a_out = alpha * (.2 + .8 * coverage)
            rgb = ((base / alpha.clamp_min(.02) + correction) * a_out + .16 * (1 - a_out))
            if extra:
                rgb = tracked_face(rgb, z, target, frame, face)
            image = rgb.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                file.mux(packet)
            if frame % 30 == 0:
                print("Reprojected", frame, flush=True)
        for packet in stream.encode():
            file.mux(packet)
    return output.read_bytes()
