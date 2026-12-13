"""Initialize native 4D velocities from multi-camera bidirectional motion."""

import torch
import torch.nn.functional as F


def oriented(velocity, spatial=0.007, duration=0.056):
    """Rotate the long axis towards the motion and preserve temporal variance.

    With three equal short eigenvalues s² the extra rank-one covariance is
    [v*T², T²-s²] outer itself divided by T²-s². Conditioning on time then
    gives cross/variance exactly v. Use the upstream left/right quaternion order.
    """
    if not duration > spatial > 0:
        raise ValueError("Expected a longer temporal than spatial axis")
    speed = velocity.norm(dim=1, keepdim=True)
    ratio = duration**2 / (duration**2 - spatial**2)
    half = 0.5 * torch.atan(speed * ratio)
    x, y, z = (velocity * half.sin() / speed.clamp_min(1e-12)).split(1, 1)
    left = torch.cat((half.cos(), -z, y, -x), 1)
    right = torch.cat((half.cos(), -z, y, x), 1)
    log_time = 0.5 * torch.log(duration**2 * (1 + speed.square() * ratio))
    return left, right, log_time


def solve_motion(rows, rhs, confidence):
    """Damped least squares, with a robust second pass across cameras."""
    eye = torch.eye(3, dtype=rows.dtype, device=rows.device)

    def fit(w):
        a = rows.transpose(1, 2) * w[:, None]
        return torch.linalg.solve(a @ rows + 0.015 * eye, a @ rhs[:, :, None]).squeeze(
            -1
        )

    initial = fit(confidence)
    disagreement = (rows @ initial[:, :, None]).squeeze(-1) - rhs
    velocity = fit(confidence / (1 + (disagreement / 0.22).square()))
    return velocity / (velocity.norm(dim=1, keepdim=True) / 2.4).clamp_min(1)


def estimate(points, owner, t, cams, fields, masks, fps, full=False):
    """Solve the differential pinhole model using the visible pixels in each view."""
    rows, rhs, confidence = [], [], []
    for c, field in fields.items():
        camera = cams[c]
        R = camera.view[:3, :3]
        local = points @ R.T + camera.view[:3, 3]
        depth = local[:, 2:]
        xy = local[:, :2] / depth
        focal = camera.k.diagonal()[:2]
        uv = xy * focal + camera.k[:2, 2]
        size = uv.new_tensor([camera.width, camera.height])

        def sample(pixels, at, size=size):
            grid = (at * 2 / size - 1)[None, None]
            return F.grid_sample(pixels[None], grid, align_corners=False)[0, :, 0].T

        # Never use an endpoint withheld from refinement.
        adj = []
        if t > 0 and (full or (t - 1) % 6):
            adj.append((field[t - 1], -1))
        if t < len(field) and (full or (t + 1) % 6):
            adj.append((field[t], 1))
        weight = 0
        total = 0
        for pair, sign in adj:
            src, dst = pair.split(2, 0)
            if sign == 1:
                src, dst = dst, src
            v = sample(src, uv)
            inv = sample(dst, uv + v)
            err = (v + inv).square().sum(1, keepdim=True)
            ok = (uv + v > 0).all(1, True) & (uv + v < size).all(1, True)
            w = ok * (err < 2.25) / (1 + err)
            total = total + sign * v * w
            weight = weight + w
        delta = total / weight.clamp_min(1e-6)
        confidence.append(
            (
                weight
                / len(adj)
                * sample(masks[c][t], uv).mul(4).clamp_max(1)
                * (2 if c == owner else 1)
            ).expand(-1, 2)
        )
        rows.append(R[None, :2] - xy[:, :, None] * R[None, 2:])
        rhs.append(delta * depth * fps / focal)
    return solve_motion(torch.cat(rows, 1), torch.cat(rhs, 1), torch.cat(confidence, 1))
