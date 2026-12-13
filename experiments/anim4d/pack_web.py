"""Compress a render-only 4DGS scene for the WebGL player. No training assets."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

FORMAT = "splat-motion/1"
COVARIANCE = [8, 9, 10, 12, 13, 14]


def write(root, name, chunks):
    path = root / (name + ".bin")
    with path.open("xb") as stream, gzip.GzipFile(
        filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=5
    ) as out:
        for chunk in chunks:
            out.write(chunk)
    print(name, path.stat().st_size, "bytes")
    return path.stat().st_size


def half(values):
    data = values.astype("<f2")
    if not np.isfinite(data).all():
        raise ValueError("Parameter outside half precision range")
    return data


def planes(data):
    # Transpose within each array to give DEFLATE long runs of high bytes.
    return np.ascontiguousarray(data).view("u1").reshape(len(data), -1).T.tobytes()


def encode_motion(x, minimum, step):
    yield planes(np.rint((x[:, :4] - minimum) / step).clip(0, 65535).astype("<u2"))
    yield planes(half(x[:, 4:8]))
    yield planes(half(x[:, COVARIANCE] * 2048))
    yield planes(half(x[:, 16:19]))
    yield np.rint(x[:, 11] * 255).clip(0, 255).astype("u1").tobytes()
    yield (x[:, 15] >= 0).astype("u1").tobytes()


def encode_sh(bands, rows):
    # Blocks keep the peak memory bounded. Preserve all 15 RGB basis terms,
    # using a separate quantization step for each Gaussian.
    for start in range(0, len(rows), 32768):
        sh = bands[rows[start : start + 32768], :15, :3].astype("f")
        scale = half(np.maximum(np.abs(sh).max(axis=(1, 2)) / 127, 1e-7))
        signed = np.rint(sh / scale[:, None, None]).clip(-127, 127).astype("i1")
        yield scale.tobytes()
        yield signed.tobytes()


def encode_eyes(src, dest, frames):
    meta = json.loads((src / "eyes.json").read_text())
    n = meta["samples"]
    if meta["views"] != [0, 1, 11, 12] or meta["frames"] != frames or n <= 0 or n % 2:
        raise ValueError("Incompatible eye stream")
    data = np.memmap(src / "eyes.bin", dtype="u1", mode="r").reshape(frames, 12 + n * 19)
    alpha = data[:, 12 + 6 * n : 12 + 7 * n]
    # A single shared mask preserves point correspondence across time.
    keep = np.any(alpha != 0, axis=0)
    if keep.sum() % 2:
        keep[np.flatnonzero(~keep)[0]] = True

    def chunks():
        for frame in data:
            yield frame[:12].tobytes()
            xyz = frame[12 : 12 + n * 6].view("<u2").reshape(-1, 3)[keep]
            yield planes(np.diff(xyz, axis=0, prepend=np.zeros_like(xyz[:1])))
            yield frame[12 + n * 6 : 12 + n * 7][keep].tobytes()
            rgb = frame[12 + n * 7 :].reshape(4, n, 3)[:, keep].copy()
            # Reversible green prediction followed by horizontal differencing.
            rgb[:, :, 0] -= rgb[:, :, 1]
            rgb[:, :, 2] -= rgb[:, :, 1]
            yield np.diff(rgb, axis=1, prepend=np.zeros_like(rgb[:, :1])).transpose(0, 2, 1).tobytes()

    return dict(count=int(keep.sum()), sigma=meta["sigma"], bytes=write(dest, "eyes", chunks()))


def pack(src, dest):
    scene = json.loads((src / "scene.json").read_text())
    if scene["format"] != "4dgs-render/1" or not 0 <= scene["degree"] <= 3:
        raise ValueError("Unsupported render scene")
    times = np.asarray(scene["times"])
    if len(times) < 2 or times[0] != 0 or not np.all(np.diff(times) > 0):
        raise ValueError("Invalid animation timestamps")
    fps = (len(times)-1) / times[-1]
    if not np.allclose(times, np.arange(len(times)) / fps, atol=1e-6):
        raise ValueError("Expected evenly spaced frames")
    x = np.fromfile(src / "motion.bin", dtype="<f4").reshape(scene["count"], 20)
    if not np.isfinite(x).all() or np.any(x[:, 7] <= 0):
        raise ValueError("Invalid motion parameters")
    if scene.get("support"):
        support = np.fromfile(src / "support.bin", dtype="u1")
        if len(support) != len(x):
            raise ValueError("Mismatched support")
        x[:, 11] *= support / 255
    # Zero-opacity instances cannot contribute at any angle or time.
    visible = x[:, 11] >= 1 / 255
    parent = scene.get("parentCount")
    if parent is not None and (not isinstance(parent, int) or not 0 < parent < len(x)):
        raise ValueError("Invalid parent count")
    x = x[visible]
    bands = np.memmap(src / "sh.bin", dtype="<f2", mode="r").reshape(max(1, scene["directional"]), 16, 4)
    rows = x[x[:, 15] >= 0, 15].astype(np.int32)
    if np.any(rows >= scene["directional"]) or not len(x):
        raise ValueError("Invalid SH rows or empty scene")
    minimum = x[:, :4].min(0)
    step = np.maximum(np.ptp(x[:, :4], axis=0) / 65535, 1e-9)
    dest.mkdir(exist_ok=True, parents=True)
    meta = dict(format=FORMAT, frames=len(times), fps=float(fps), count=len(x),
                directional=len(rows), config=scene["config"], minimum=minimum.tolist(),
                step=step.tolist(), motionBytes=write(dest, "motion", encode_motion(x, minimum, step)),
                shBytes=write(dest, "sh", encode_sh(bands, rows)))
    if parent is not None:
        meta["faceStart"] = int(visible[:parent].sum())
    if (src / "eyes.json").exists():
        meta["eyes"] = encode_eyes(src, dest, len(times))
    with (dest / "scene.json").open("x") as stream:
        json.dump(meta, stream, allow_nan=False)
    print(len(x), "animated splats,", len(rows), "with SH")
    return meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", type=Path)
    cli.add_argument("destination", type=Path, help="A new folder for web assets")
    args = cli.parse_args()
    pack(args.scene, args.destination)
