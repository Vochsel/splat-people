"""Native calibrated-camera controls using the official reconstruction code."""
import cv2
import torch
from fdanyone.reconstruction.checkpoint import load_render_model
from fdanyone.reconstruction.rasterizer import Camera, render


def png(rgb):
    return cv2.imencode(".png", rgb[..., ::-1])[1].tobytes()


@torch.no_grad()
def run(stage):
    meta, model = load_render_model("/root/fashion.npz", "cuda")
    cfg = meta["config"]

    def frame(camera, t):
        cam = Camera(camera, "cuda", near=cfg["near"], far=cfg["far"],
                     space_scale=cfg["space_scale"], image_scale=1.0)
        rgb, a, _ = render(model, cam, meta["times"][t], marginal_threshold=cfg["marginal_threshold"])
        return ((rgb + 0.2*(1-a)).clamp(0, 1)*255).round().byte().permute(1, 2, 0).cpu().numpy()

    images = {}
    if stage == "tracks":
        import io
        import numpy as np

        # The Pexels sample stays inside this window. Intrinsics in subsequent fits subtract (152, 96).
        for i in (20, 22, 0):
            frames = []
            for t in range(len(meta["times"])):
                im = frame(meta["cameras"][i], t)
                frames.append(im[96:496, 152:552].copy())
            buf = io.BytesIO()
            np.savez_compressed(buf, rgb=np.stack(frames))
            images[f"cam{i}.npz"] = buf.getvalue()
            print("Rendered", i, len(frames), flush=True)
        return images
    for i in (20, 21, 22, 23, 0):
        for t in (0, 30, 60, 90):
            im = frame(meta["cameras"][i], t)
            images[f"cam{i}-{t}.png"] = png(im if i == 22 else im[:460])
    return images
