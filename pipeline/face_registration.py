"""Source-camera registration for a degree-zero human splat."""

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

C0 = 0.28209479177387814


@njit(cache=False)
def composite(w, h, order, xy, cov, color, opacity, z):
    pixels = np.zeros((h, w, 5), np.float32)
    for i in order:
        u, v = xy[i]
        a, b, c = cov[i]
        det = a * c - b * b
        if det <= 0 or opacity[i] < 1 / 255:
            continue
        for y in range(max(0, int(v - 3.33 * np.sqrt(c))), min(h, int(v + 3.33 * np.sqrt(c)) + 1)):
            dy = y + 0.5 - v
            for x in range(max(0, int(u - 3.33 * np.sqrt(a))), min(w, int(u + 3.33 * np.sqrt(a)) + 1)):
                dx = x + 0.5 - u
                dst = pixels[y, x]
                if dst[3] > 0.9999:
                    continue
                r2 = (c * dx * dx - 2 * b * dy * dx + a * dy * dy) / det
                if r2 > 11.1:
                    continue
                alpha = min(0.999, opacity[i] * np.exp(-0.5 * r2))
                if alpha < 1 / 255:
                    continue
                blend = alpha * (1 - dst[3])
                for k in range(3):
                    dst[k] += color[i, k] * blend
                if dst[3] < 0.44 <= dst[3] + blend:
                    dst[4] = z[i]
                dst[3] += blend
    return pixels


def render(data, R, t, K, w, h, orthographic=False):
    pt = data[:, :3] @ R.T + t
    z = pt[:, 2]
    ids = np.where(z > 1.0e-5)[0]
    order = ids[np.argsort(z[ids])]
    focal = K.diagonal()[:2]
    uv = pt[:, :2] if orthographic else pt[:, :2] / np.maximum(z[:, None], 1e-5)
    xy = uv * focal + K[:2, 2]
    cov = np.empty((len(data), 3), np.float32)
    for chunk in np.array_split(np.arange(len(data)), min(24, len(data))):
        item = data[chunk]
        axes = (R @ Rotation.from_quat(item[:, [11, 12, 13, 10]]).as_matrix()) * np.exp(item[:, None, 7:10])
        jac = axes[:, :2]
        if not orthographic:
            jac = (jac - uv[chunk, :, None] * axes[:, 2:]) / np.maximum(z[chunk, None, None], 1e-5)
        jac = jac * focal[None, :, None]
        var = jac @ jac.transpose(0, 2, 1)
        cov[chunk] = var[:, [0, 0, 1], [0, 1, 1]] + [0.3, 0, 0.3]
    color = np.clip(0.5 + C0 * data[:, 3:6], 0, 1)
    return composite(w, h, order, xy, cov, color, 1 / (1 + np.exp(-data[:, 6].clip(-60, 60))), z)


def displace(points, R, t, K, depth, flow, height):
    q = points @ R.T + t
    z = q[:, 2]
    xy = (q @ K.T)[:, :2] / np.maximum(z[:, None], 0.001) - 0.5
    field = np.dstack([flow, depth]).astype("f")
    sampled = np.concatenate(
        [
            cv2.remap(field, c.astype("f")[:, None], None, cv2.INTER_LINEAR)[:, 0]
            for c in np.array_split(xy, max(1, (len(xy) + 29999) // 30000))
        ]
    )
    # A smooth depth falloff keeps every visible layer together around the eyes.
    # Hidden surfaces outside a narrow band retain their original coordinates.
    dist = np.abs(z - sampled[:, 2]) / height
    u = ((dist - 0.009) / 0.038).clip(0, 1)
    confidence = (1 - u * u * (3 - 2 * u)) * (sampled[:, 2] > 0) * (z > 0)
    movement = sampled[:, :2] * confidence[:, None]
    delta = movement * z[:, None] / K.diagonal()[:2]
    return delta @ R[:2]


def register(data, meta, mask, photo):
    h, w = mask.shape
    source = meta["sourceCamera"]
    K = np.array(source["K"])
    view = np.array(source["view"])
    R, t = view[:3, :3], view[:3, 3]
    target = photo * mask[..., None] + 0.72 * (1 - mask[..., None])
    rendered = render(data, R, t, K, w, h)

    def gray(rgb):
        pixels = np.rint(rgb.clip(0, 1) * 255).astype("uint8")
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)

    before = gray(rendered[..., :3] + 0.72 * (1 - rendered[..., 3:4]))
    target = gray(target)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(before, target, None)
    # Bound displacement and strain to avoid tearing thin features.
    blur = cv2.GaussianBlur(flow, (0, 0), 4.5)
    limit = min(w, h) * 0.015
    flow = blur / np.maximum(1, np.linalg.norm(blur, axis=2, keepdims=True) / limit)
    dy, dx = np.gradient(flow, axis=(0, 1))
    strain = np.sqrt((dx**2 + dy**2).sum(2))
    trust = cv2.GaussianBlur(np.exp(-(np.maximum(strain - 0.22, 0) ** 2) * 4), (0, 0), 4)
    movement = displace(data[:, :3], R, t, K, rendered[..., 4], flow * trust[..., None], meta["height"])
    data[:, :3] += movement
    meta["shiftP95"] = float(np.percentile(np.linalg.norm(movement, axis=1), 95) / meta["height"])

    if not np.isfinite(data).all():
        raise ValueError("Nonfinite face refinement")
    return data
