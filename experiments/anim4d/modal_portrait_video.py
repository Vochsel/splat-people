"""One source movie to synchronized relative depth and coverage for the WebGL splat player."""
import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import modal_splat as ms  # noqa: E402

app = modal.App("splat-video-depth")
VDA = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
WEIGHTS = "256875362cff76724b920335dfb4b29dd611f66e"
image = (ms.train_image.pip_install("einops", "easydict", "imageio-ffmpeg", "tqdm", "numpy<2")
         .run_commands(
             "apt-get update && apt-get install -y curl",
             f"mkdir -p /opt/vda && curl -fsSL --retry 3 https://codeload.github.com/DepthAnything/Video-Depth-Anything/tar.gz/{VDA} | tar -xz -C /opt/vda --strip-components=1",
             f"curl -fsSL --retry 3 https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/{WEIGHTS}/video_depth_anything_vits.pth -o /opt/vda/model.pth",
             "curl -fsSL --retry 3 https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.torchscript -o /opt/vda/matte.pt")
         .add_local_python_source("modal_splat"))


@app.function(image=image, gpu="L40S", timeout=600, retries=0, max_containers=1, memory=24576)
def depth(source: bytes):
    import cv2
    import imageio_ffmpeg
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/vda")
    from video_depth_anything.video_depth import VideoDepthAnything

    Path("/tmp/source.mp4").write_bytes(source)
    cap = cv2.VideoCapture("/tmp/source.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (540, 960), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    cap.release()
    if not 1 <= len(frames) <= 240 or fps <= 0:
        raise ValueError("Expected a short portrait video")
    frames = np.stack(frames)
    net = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    net.load_state_dict(torch.load("/opt/vda/model.pth", map_location="cpu", weights_only=True))
    net.cuda().eval()
    matte = torch.jit.load("/opt/vda/matte.pt", map_location="cuda").eval()
    alphas = []
    with torch.inference_mode():
        depths, _ = net.infer_video_depth(frames, fps, input_size=518, device="cuda", fp32=False)
        state = [None] * 4
        for rgb in frames:
            x = torch.from_numpy(rgb).permute(2, 0, 1).cuda()[None].float() / 255
            _, a, *state = matte(x, *state, 0.5)
            alphas.append(a[0, 0].cpu().numpy())
    alpha = np.stack(alphas)
    if depths.shape != alpha.shape or not np.isfinite(depths).all():
        raise ValueError("Invalid depth sequence")
    lo, hi = np.percentile(depths[alpha > 0.95], [1, 99.95])
    # One depth scale over the whole clip. Per-frame extrema cause the face to pulsate.
    path = "/tmp/geometry.mp4"
    with subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
                           "-pix_fmt", "gray", "-s", "1080x960", "-r", str(fps), "-i", "-",
                           "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "9",
                           "-preset", "fast", "-movflags", "+faststart", path], stdin=subprocess.PIPE) as encoder:
        for d, a in zip(depths, alpha, strict=True):
            d = np.clip((d - lo)/(hi - lo), 0, 1)
            # Propagate foreground depth into fine strands at the silhouette.
            edge = cv2.dilate(d, np.ones((9, 9), np.uint8))
            d += (edge-d) * (1-a)
            encoder.stdin.write((np.hstack((d, a)).clip(0, 1)*255).round().astype("uint8").tobytes())
    if encoder.returncode:
        raise RuntimeError("Geometry encode failed")
    print(len(frames), fps, float(lo), float(hi), float(alpha.mean()))
    return Path(path).read_bytes()


@app.local_entrypoint()
def main():
    cost = float(json.loads(subprocess.check_output(["modal", "billing", "summary", "--json"]))["metered_cost"])
    if not 0 <= cost < 120:
        raise RuntimeError("Budget stop")
    lab = ROOT / "out/lab"
    (lab / "curls-geometry.mp4").write_bytes(depth.remote((lab / "curls-speaks.mp4").read_bytes()))
