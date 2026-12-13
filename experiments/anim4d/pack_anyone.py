"""Prepare the upstream 4DAnyone render NPZ for /anyone.html, using its CPU covariance reference."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def support_weights(data, meta, hull):
    """Constant per-Gaussian weights prevent time-varying threshold flicker."""
    from scipy.spatial import cKDTree

    info = json.loads((hull / "metadata.json").read_text())
    times = np.asarray(meta["times"])
    if len(info["frames"]) != len(times) or not np.all(np.diff(times) > 0):
        raise ValueError("Hull timestamps incompatible with render model")
    # Evaluate the conditional center at the camera frame closest to peak opacity.
    indices = np.searchsorted((times[1:] + times[:-1]) / 2, data[:, 0, 3])
    distance = np.empty(len(indices))
    for index, t in enumerate(times):
        mask = indices == index
        dt = t - data[mask, 0, 3:4]
        xyz = (data[mask, 0, :3] + dt * data[mask, 1, :3]) * meta["config"]["space_scale"]
        cloud = np.load(hull / (info["frames"][index]["frame"] + ".npy"), allow_pickle=False)
        distance[mask] = cKDTree(cloud).query(xyz)[0] / info["voxel_size"]
    # The Curls grid crops the forearms in several views. Allow more slack in
    # front of the lower torso, where a strict silhouette hull cuts into hands.
    _, y, z = (data[:, 0, :3] * meta["config"]["space_scale"]).T
    wrist = np.clip((1.25-y)/0.15, 0, 1) * np.clip((z-0.1)/0.1, 0, 1)
    u = np.clip(2.5 + 2.5*wrist - distance, 0, 1)
    return np.rint(255 * u**2 * (3 - 2*u)).astype(np.uint8)


def pack(path, dest, hull=None, parent=None):
    from fdanyone.reconstruction.gaussian import covariance4

    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        if meta["format"] != "4dgs-render/1" or not 0 <= meta["degree"] <= 3:
            raise ValueError("Unsupported render file")
        params = {k: archive[k] for k in archive.files if k != "metadata"}
    count = len(params["xyz"])
    if parent:
        with np.load(parent, allow_pickle=False) as base:
            ref = json.loads(base["metadata"].tobytes())
            prefix = len(base["xyz"])
            if not 0 < prefix < count or any(ref[key] != meta[key] for key in ("times", "config", "cameras", "degree")):
                raise ValueError("Mismatched parent geometry or timeline")
            if any(not np.array_equal(base[k], v[:prefix]) for k, v in params.items()):
                raise ValueError("Parent splats changed during refinement")
            meta.update(parentCount=prefix, parentStep=ref["step"])
    # Five RGBA texels per splat. Keep only nonzero higher bands in a second texture.
    data = np.zeros((count, 5, 4), dtype="<f4")
    data[:, 0, :3] = params["xyz"]
    data[:, 0, 3] = params["time"].ravel()
    data[:, 2, 3] = torch.from_numpy(params["opacity"]).float().sigmoid().numpy().ravel()
    data[:, 4, :3] = params["dc"][:, 0]
    for start in range(0, count, 32768):
        subset = slice(start, start + 32768)
        cov, velocity, variance = covariance4(
            *(torch.from_numpy(params[k][subset]).double() for k in ("scale", "time_scale", "left", "right")),
            packed=True,
        )
        data[subset, 1, :3] = velocity.numpy()
        data[subset, 1, 3] = variance.sqrt().numpy().ravel()
        data[subset, 2, :3] = cov[:, :3].numpy()
        data[subset, 3, :3] = cov[:, 3:].numpy()
    bands = params["sh"][:, :(meta["degree"] + 1)**2 - 1]
    active = np.any(bands != 0, axis=(1, 2))
    data[:, 3, 3] = -1
    data[active, 3, 3] = np.arange(active.sum())
    sh = np.zeros((max(1, active.sum()), 16, 4), dtype="<f2")
    sh[:active.sum(), :bands.shape[1], :3] = bands[active]
    if not np.isfinite(data).all() or not np.isfinite(sh).all() or np.any(data[:, 1, 3] <= 0):
        raise ValueError("Invalid conditional parameters")
    meta.update(count=count, directional=int(active.sum()), source=path.name)
    print(path.name, count, "Gaussians,", active.sum(), "with angular color")
    dest.mkdir(parents=True, exist_ok=True)
    if hull:
        weights = support_weights(data, meta, hull)
        weights.tofile(dest / "support.bin")
        meta["support"] = "support.bin"
        print("Outliers", int((weights == 0).sum()), "faded", int(((weights > 0) & (weights < 255)).sum()))
    data.tofile(dest / "motion.bin")
    sh.tofile(dest / "sh.bin")
    (dest / "scene.json").write_text(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Path to pinned 4DAnyone source")
    parser.add_argument("npz", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("out/anyone"))
    parser.add_argument("--hull", type=Path, help="Optional Curls initialization folder. Requires scipy.")
    parser.add_argument("--parent", type=Path, help="Verify a frozen NPZ prefix for an instant viewer comparison")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    pack(args.npz, args.dest, args.hull, args.parent)
