"""Optional sampled 3D eye Gaussians with appearance from generated cameras only."""

import json

import cv2
import numpy as np
from face_anyone import LAB, triangulate
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay

VIEWS = (0, 1, 11, 12)
ALL = VIEWS + (13, 23)
EYES = ((33, 133, 159, 145), (362, 263, 386, 374))


def grid():
    # Define a sampling domain around each eye in the lower frontal view.
    x, y = np.meshgrid(np.arange(-46, 47), np.arange(-30, 31))
    return np.stack((x.ravel(), y.ravel()), 1) * 0.79


def sample(points, anchors, locations):
    tri = Delaunay(points)
    faces = tri.find_simplex(locations)
    affine = tri.transform[faces]
    uv = np.einsum("nij,nj->ni", affine[:, :2], locations - affine[:, 2])
    weights = np.c_[uv, 1 - uv.sum(1)]
    result = np.einsum("ni,nij->nj", weights, anchors[tri.simplices[faces]])
    return result, faces >= 0


def main():
    root = LAB.parent / "curls360-six"
    scene = json.loads((root / "scene.json").read_text())
    names = {c: f"target-{c:02d}" if c < 12 else f"upper-orbit-{c}" for c in ALL}
    tracks = {
        c: np.load(LAB / (name + ".npy"))[:, :, :2]
        + ([112, 128] if c >= 12 else [0, 0])
        for c, name in names.items()
    }
    xyz = triangulate(scene, tracks)
    # Keep the overall head motion. Filter high frequency noise in estimated
    # depth only. Eyelid and iris motion still comes from the current frame.
    xyz[:, :, 2] = gaussian_filter1d(xyz[:, :, 2], 0.65, axis=0)
    caps = {c: cv2.VideoCapture(str(LAB / (names[c] + ".mp4"))) for c in VIEWS}
    uv = grid()
    n = len(uv) * 2
    weight = np.clip((1 - np.linalg.norm(uv / [36, 23], axis=1)) * 3.6, 0, 1)
    with (root / "eyes.bin").open("wb") as stream:
        for t in range(len(scene["times"])):
            centers = np.array([tracks[0][t, list(ids)].mean(0) for ids in EYES])
            locations = (centers[:, None] + uv).reshape(-1, 2)
            dst = np.concatenate([xyz[t], *[tracks[c][t] for c in VIEWS]], 1)
            result, valid = sample(tracks[0][t], dst, locations)
            pts = result[:, :3]
            # Displace by a few millimeters along the viewing direction so the
            # tracked surface can clear the blurred fit. Depth test against
            # other Gaussians is retained, including near hair.
            pts[:, 2] += 0.065
            origin = pts.mean(0).astype("<f4")
            origin.tofile(stream)
            (pts - origin).astype("<f2").tofile(stream)
            np.rint(245 * np.tile(weight, 2) * valid).astype("u1").tofile(stream)
            for j, c in enumerate(VIEWS):
                ok, img = caps[c].read()
                if not ok:
                    raise ValueError(f"Missing frame {c} {t}")
                xy = result[:, 3 + j * 2 : 5 + j * 2] - (
                    [112, 128] if c == 12 else [0, 0]
                )
                rgb = cv2.remap(
                    img, xy.astype("f").reshape(-1, 1, 2), None, cv2.INTER_CUBIC
                )[:, 0, ::-1]
                rgb.tofile(stream)
    for cap in caps.values():
        cap.release()
    (root / "eyes.json").write_text(
        json.dumps(
            {
                "samples": n,
                "sigma": 0.0039,
                "views": VIEWS,
                "frames": len(scene["times"]),
            }
        )
    )
    print(n, "eye splats per frame")


if __name__ == "__main__":
    main()
