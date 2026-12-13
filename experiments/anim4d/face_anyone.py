"""Generate tracked facial Gaussians anchored by three calibrated views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parent.parent.parent
LAB = ROOT / "out/lab"
OUT = ROOT / "out/anyone"


def triangulate(meta, tracks):
    eqs, rhs = [], []
    for i, xy in tracks.items():
        c = meta["cameras"][i]
        proj = np.array(c["K"]) @ np.array(c["w2c"])[:3]
        proj[:, 3] /= meta["config"]["space_scale"]
        if not np.isfinite(xy).all():
            raise ValueError(f"Incomplete tracks in camera {i}")
        rows = proj[:2] - xy[..., None] * proj[2]
        eqs.append(rows[..., :3])
        rhs.append(-rows[..., 3:])
    a, b = np.concatenate(eqs, -2), np.concatenate(rhs, -2)
    return (np.linalg.pinv(a) @ b)[..., 0]


def fit(source, target):
    # Retain real mouth and eye motion. Only fit scale, rotation and translation to the generated head.
    x = source - source.mean(1, keepdims=True)
    y = target - target.mean(1, keepdims=True)
    u, s, v = np.linalg.svd(x.transpose(0, 2, 1) @ y)
    r = u @ v
    if (np.linalg.det(r) < 0).any():
        raise ValueError("Reflected landmark fit")
    k = s.sum(1) / (x**2).sum((1, 2))
    result = (x @ r) * gaussian_filter1d(k, 3)[:, None, None] + target.mean(1, keepdims=True)
    # Smooth detector jitter in the residual, keeping the head trajectory.
    return result + gaussian_filter1d(target - result, 1.6, axis=0) * 0.35


def surface(basis, shape, step, width):
    # Sample the current triangle area. A closed mouth can expand from 1 px to
    # over 80 px between lips. Samples placed only on frame zero leave holes.
    tri = Delaunay(basis)
    lo, hi = np.floor(basis.min(0) / step), np.ceil(basis.max(0) / step)
    x, y = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    grid = np.stack([x.ravel(), y.ravel()], -1) * step
    ids = tri.find_simplex(grid)
    keep = ids >= 0
    grid, ids = grid[keep], ids[keep]
    transform = tri.transform[ids]
    uv = np.einsum("nij,nj->ni", transform[:, :2], grid-transform[:, 2])
    weights = np.c_[uv, 1-uv.sum(1)]
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(basis.astype("int32")), 1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    feather = np.clip(distance[grid[:, 1].astype(int), grid[:, 0].astype(int)] / width, 0, 1)
    return grid.astype("f"), weights, tri.simplices[ids], feather


def build(curls=False):
    dest = ROOT / "out/curls360" if curls else OUT
    meta = json.loads((dest / "scene.json").read_text())
    if curls:
        frames = np.rint(np.array(meta["times"]) * 24).astype(int)
        src = np.load(LAB / "curls-speaks.npy")[frames, :468]
        tracks = {i: np.load(LAB / f"target-{i:02d}.npy")[:, :468, :2] for i in (11, 0, 1)}
        video = LAB / "curls-speaks.mp4"
        step, width, offset, sigma = 1.4, 46, 0.080, 0.0044
        camera = np.array([0, 15.3, 28])
    else:
        src = np.load(LAB / "upper.npy")[:, :468]
        frames = np.arange(len(src))
        tracks = {i: np.load(LAB / f"gpu/tracks/cam{i}.npy")[:, :468, :2] + [152, 96] for i in (20, 22, 0)}
        video = LAB / "upper.mp4"
        step, width, offset, sigma = 1.28, 24, 0.105, 0.0058
        camera = np.array([0, 17, 26])
    if len(src) != len(meta["times"]) or not np.isfinite(src).all():
        raise ValueError("Incomplete source track")
    target = triangulate(meta, tracks)
    xyz = fit(src, target)
    print("median 3D landmark residual (training units)", np.median(np.linalg.norm(xyz-target, axis=2)))
    cap = cv2.VideoCapture(str(video))
    shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    locations, weights, indices, feather = surface(src[0, :, :2], shape, step, width)
    last = -1
    # The player can use one stride for every frame. Transparent padding
    # accommodates changes in face area without resampling or thinning it.
    n = len(locations)
    if curls:
        n = max(int(cv2.contourArea(cv2.convexHull(pts[:, :2].astype("f"))) / step**2) for pts in src) + 1024
    n += n % 2  # Align each 12 + 10*n byte record to the float32 origin.
    print(n, "surface samples/frame")
    with (dest / "face.bin").open("wb") as out:
        for frame, anchors in enumerate(xyz):
            while last < frames[frame]:
                ok, im = cap.read()
                if not ok:
                    raise ValueError("Missing reference frame")
                last += 1
            if curls:
                locations, weights, indices, feather = surface(src[frame, :, :2], shape, step, width)
            else:
                locations = np.einsum("ij,ijk->ik", weights, src[frame, indices, :2]).astype("f")
            points = np.einsum("ij,ijk->ik", weights, anchors[indices])
            # OpenCV remap limits each output dimension to 32766 pixels.
            rgb = np.concatenate([cv2.remap(im, chunk.reshape(-1, 1, 2), None, cv2.INTER_LINEAR)[:, 0, ::-1]
                                  for chunk in np.array_split(locations, (n + 31999) // 32000)])
            # Offset by a small fraction of the fitted face width to clear existing low-resolution splats.
            rays = camera - points
            points += offset * rays / np.linalg.norm(rays, axis=1)[:, None]
            origin = points.mean(0).astype("<f4")
            origin.tofile(out)
            positions = np.zeros((n, 3), dtype="<f2")
            colors = np.zeros((n, 4), dtype="uint8")
            positions[:len(points)] = points - origin
            colors[:len(points), :3] = rgb
            colors[:len(points), 3] = 245 * feather
            positions.tofile(out)
            colors.tofile(out)
    cap.release()
    (dest / "face.json").write_text(json.dumps(dict(samples=n, frames=len(xyz), sigma=sigma)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curls", action="store_true")
    build(parser.parse_args().curls)
