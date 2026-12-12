"""Cross-view detail targets and tangent Gaussians for the portrait refinement."""

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization
from PIL import Image
from scipy.spatial.transform import Rotation
from torch.nn import functional as F
from train_splat import C0, blur, sibling


def smooth(x, sigma):
    return blur(x.permute(2, 0, 1)[None], sigma)[0].permute(1, 2, 0)


@torch.no_grad()
def training_targets(parser, camera, render, count, anchor):
    """Guide other angles with actual orbit observations. Never read held-out images here."""
    targets = []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def grey(rgb):
        arr = (rgb.clamp(0, 1) * 255).byte().cpu().numpy()
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    for j in range(count):
        if j % 8 == 0 or j == anchor:
            continue
        cam = camera(j)
        r, a = render(cam)
        obs = (
            torch.as_tensor(
                np.array(Image.open(sibling(parser.image_paths[j], "rgba"))), device=r.device
            ).float()
            / 255
        )
        comp = obs[..., :3] * obs[..., 3:] + 0.72 * (1 - obs[..., 3:])
        flow = dis.calc(grey(r), grey(comp), None)
        flow = cv2.GaussianBlur(flow, (0, 0), 3)
        shift = torch.as_tensor(flow, device=r.device).clamp(-8, 8)
        h, w = r.shape[:2]
        y, x = torch.meshgrid(
            torch.arange(h, device=r.device), torch.arange(w, device=r.device), indexing="ij"
        )
        xy = torch.stack([x, y], -1) + 0.5 + shift
        grid = xy * r.new_tensor([2 / w, 2 / h]) - 1
        warped = F.grid_sample(
            comp.permute(2, 0, 1)[None],
            grid[None],
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )[0].permute(1, 2, 0)
        mismatch = smooth(warped - r, 3).abs().mean(-1, True)
        keep = (smooth(a, 1.75) > 0.97) & (smooth(obs[..., 3:], 1.75) > 0.97)
        conf = keep * torch.exp(-mismatch.square() / 0.013)
        # Preserve stable detail. Do not teach a different silhouette or replace
        # high-resolution features with a softer video frame.
        high = (warped - smooth(warped, 1.1)).clamp(-0.095, 0.095)
        base_high = (r - smooth(r, 1.25)).clamp(-0.08, 0.08)
        goal = r + conf * (0.68 * (warped - r) + 0.38 * high) + 0.3 * base_high * keep
        targets.append((cam, goal.half()))
    return targets


def surface_depth(data, cam, view, height):
    i, K, w, h = cam
    z = (data[:, :3] @ view[i, 2, :3] + view[i, 2, 3]) / height
    moments = torch.stack([z, z.square(), torch.ones_like(z)], dim=1)
    sums, opacity, _ = rasterization(
        data[:, :3].contiguous(),
        data[:, 10:].contiguous(),
        data[:, 7:10].exp(),
        1 - (1 - data[:, 6].sigmoid()).pow(2.35),
        moments,
        view[i : i + 1],
        K[None],
        w,
        h,
        packed=False,
    )
    depth, second = (sums[0, :, :, :2] / opacity[0].clamp_min(1e-5)).unbind(2)
    variance = (second - depth.square()).clamp_min(0)
    valid = (opacity[0, :, :, 0] > 0.965) & (depth > 0) & (variance < 0.028**2)
    mask = valid.float()[..., None]
    # Normalized convolution avoids introducing a phantom shelf at the silhouette.
    den = smooth(mask, 2.4)
    mean = smooth(depth[..., None] * mask, 2.4) / den.clamp_min(0.001)
    valid &= ((depth - mean[..., 0]).abs() < 0.009) & (den[..., 0] > 0.72)
    return mean[..., 0] * height, valid


def frame_quat(n):
    # The two tangent axes span the local surface. Use a right-handed frame.
    axis = torch.zeros_like(n)
    axis.scatter_(1, n.abs().argmin(1, keepdim=True), 1)
    u = F.normalize(torch.cross(axis, n, dim=1), dim=1)
    v = torch.cross(n, u, dim=1)
    m = torch.stack([u, v, n], dim=2)
    q = Rotation.from_matrix(m.double().cpu().numpy()).as_quat()
    return torch.tensor(q[:, [3, 0, 1, 2]], device=n.device, dtype=n.dtype)


@torch.no_grad()
def seed(data, view, front, photo, weight, targets, height, render):
    """Keep each new centre tied to an observed 3D surface across nearby views."""
    pieces = [data]
    axes = torch.stack([view[c[0], 2, :3] for c, _ in targets])
    # Angular farthest-point sampling works even after the solver drops frames.
    angles = axes @ view[front[0], 2, :3]
    chosen = []
    for _ in range(8):
        k = int(angles.argmin())
        if angles[k] > 0.95:
            break
        chosen.append(k)
        angles = torch.maximum(angles, axes @ axes[k])
    gen = torch.Generator(device=data.device).manual_seed(902)
    cache = {}

    def depth(cam):
        key = (cam[0], cam[-2], cam[-1])
        if key not in cache:
            cache[key] = surface_depth(data, cam, view, height)
        return cache[key]

    # Every seed uses the original cloud. No sample can vote for its own support.
    for k in [None, *chosen]:
        if k is None:
            cam, color, trust = front, photo, weight[..., 0]
            limit = 620000
        else:
            cam, goal = targets[k]
            color = goal.float()
            trust = render(cam)[1][..., 0]
            limit = 46000
        i, K, w, _h = cam
        V = view[i]
        z, valid = depth(cam)
        mask = valid & (trust > 0.51)
        energy = (color - smooth(color, 1.4)).abs().mean(2)
        ids = torch.where(mask.flatten())[0]
        if not ids.numel():
            continue
        priority = torch.rand(ids.shape, generator=gen, device=ids.device).clamp_min(1e-8).log()
        priority /= 0.005 + energy.flatten()[ids]
        ids = ids[priority.topk(min(len(ids), limit)).indices]
        y, x = ids // w, ids % w
        rays = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], dim=1).float() @ K.inverse().T
        unit = z[y, x, None] / K[0, 0]
        world = ((z[y, x, None] - 1.3 * unit) * rays - V[:3, 3]) @ V[:3, :3]
        # Require agreement with another camera, reject foreground floaters.
        support = torch.zeros_like(x)
        reject = torch.zeros_like(x)
        sim = axes @ V[2, :3]
        neighbours = (sim - 0.961).abs().argsort()[:5].tolist()
        for j in neighbours:
            other = targets[j][0]
            idx, intr, ww, hh = other
            if idx == i or sim[j] < 0.71:
                continue
            zj, good = depth(other)
            p = (world @ view[idx, :3, :3].T + view[idx, :3, 3]) @ intr.T
            u, v = (p[:, :2] / p[:, 2:].clamp_min(0.001)).long().T
            inside = (u >= 0) & (u < ww) & (v >= 0) & (v < hh)
            u, v = u.clamp(0, ww - 1), v.clamp(0, hh - 1)
            delta = (p[:, 2] - zj[v, u]) / height
            observed = inside & good[v, u]
            support += observed & (delta.abs() < 0.021)
            reject += observed & (delta < -0.025)
        keep = (support >= 1) & (reject <= 1)
        if not keep.any():
            continue
        unit, rays, world, x, y = unit[keep], rays[keep], world[keep], x[keep], y[keep]
        # Finite differences in camera space, including perspective ray divergence.
        dzdy, dzdx = torch.gradient(z)
        dx, dy = rays * dzdx[y, x, None], rays * dzdy[y, x, None]
        dx[:, 0] += unit[:, 0]
        dy[:, 1] += z[y, x] / K[1, 1]
        normal = F.normalize(torch.cross(dx, dy, dim=1), dim=1)
        footprint = (normal * F.normalize(rays, dim=1)).sum(1, keepdim=True).abs().clamp(0.33, 1)
        size = unit * (0.54 if k is None else 0.77) / footprint.sqrt()
        patch = data.new_zeros((len(world), 14))
        patch[:, :3] = world
        patch[:, 3:6] = ((color[y, x] + 0.32 * (color - smooth(color, 1.1))[y, x]).clamp(0, 1) - 0.5) / C0
        patch[:, 6] = 0.05 if k is None else -1.0
        patch[:, 7:10] = (size * size.new_tensor([1, 1, 0.2])).log()
        patch[:, 10:] = frame_quat(normal @ V[:3, :3])
        pieces.append(patch)
        print("Surface", i, len(patch), "/", len(ids))
    return torch.cat(pieces)


def band_loss(error):
    # Laplacian pyramid residual. The coarser scale penalizes colour drift and
    # the fine band promotes matching the positions of strands and stitches.
    x = error.permute(2, 0, 1)[None]
    low = F.avg_pool2d(x, 2, 2, ceil_mode=True)
    band = x - F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return 0.68 * band.abs().mean() + 0.36 * low.abs().mean()
