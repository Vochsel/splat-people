"""CPU A/B for a patched 4DAnyone checkout. Measures transport after 8-bit VAE output."""
import argparse
import json
import sys
import tempfile
from fractions import Fraction
from itertools import islice
from pathlib import Path

import av
import cv2
import numpy as np


def measure(frames, folder, lossless):
    from fdanyone.video import write_video

    path = write_video(iter(frames), folder / "video.mp4", Fraction(16), lossless_rgb=lossless)
    mse, changed, disk = [], 0, path.stat().st_size
    with av.open(str(path)) as stream:
        for i, (src, decoded) in enumerate(zip(frames, stream.decode(video=0), strict=True)):
            assert decoded.pts * decoded.time_base == Fraction(i, 16)
            image = decoded.to_ndarray(format="bgr24")
            suffix, options = ((".png", [cv2.IMWRITE_PNG_COMPRESSION, 1]) if lossless
                               else (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95]))
            ok, buf = cv2.imencode(suffix, image, options)
            assert ok
            disk += buf.nbytes
            output = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
            changed += np.any(output != src, axis=2).sum().item()
            mse.append(np.mean((src.astype(np.float32) - output) ** 2))
    if lossless and changed:
        raise ValueError("RGB mismatch in lossless path")
    return dict(psnr_db=round(float(10 * np.log10(255**2 / np.mean(mse))), 2) if changed else None,
                changed_pixels=changed, video_and_images_bytes=disk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    for clip in args.clips:
        with av.open(str(clip)) as stream:
            frames = [f.to_ndarray(format="rgb24") for f in islice(stream.decode(video=0), args.frames)]
        if not frames:
            raise ValueError(f"No frames in {clip}")
        with tempfile.TemporaryDirectory() as work:
            print(json.dumps(dict(clip=clip.name, shape=frames[0].shape, frames=len(frames),
                                  baseline=measure(frames, Path(work), False),
                                  lossless=measure(frames, Path(work), True))))
