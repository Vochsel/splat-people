"""Try another video-to-video model on an existing run's combo proxy shot, then train it like the main run.

    uv run pipeline/v2v_alt.py maya o3      # -> out/maya-o3/   (Kling O3 Pro v2v edit, ~$0.17/s, <= 15 s)
    uv run pipeline/v2v_alt.py maya v4      # -> out/maya-v4/   (Kling v4 v2v edit 1080p, ~$0.28/s, <= 30 s)
    uv run pipeline/make.py maya-o3         # resumes: only face check, cameras and Modal run

Copies the source run's images, proxy and combo render into out/<name>-<tag>/ and puts the new video there as
recast_combo.mp4, so make.py skips straight to training.
"""

import json
import shutil
import sys
from pathlib import Path

import fal_client

sys.path.insert(0, str(Path(__file__).parent))
import generate as gen  # noqa: E402
import make  # noqa: E402

LABELS = {"o3": "Kling O3 Pro video edit", "v4": "Kling v4 video edit 1080p"}
MODELS = {
    "o3": "fal-ai/kling-video/o3/pro/video-to-video/edit",
    "v4": "kling/v4/video-to-video/edit",
}
PROMPT = (
    "Replace the grey 3D figure in @Video1 with the real person @Element1, photorealistic: same face, "
    "hair and clothing as @Element1. The camera circles a close-up of the head, then pulls back while "
    "still circling to show the whole body. Keep the camera motion, timing, framing, pose and silhouette "
    f"exactly as in @Video1. {make.FROZEN} {make.STEADY_LIGHT}"
)
COPY = ["front.png", "back.png", "head_ref.png", "proxy.glb", "proxy_combo.mp4", "quality.json",
        "proxy_render_combo"]


def main():
    name, tag = sys.argv[1], sys.argv[2]
    src, dst = Path("out") / name, Path("out") / f"{name}-{tag}"
    dst.mkdir(parents=True, exist_ok=True)
    gen.STATUS_DIR = dst
    for f in COPY:
        s = src / f
        if s.is_dir():
            shutil.copytree(s, dst / f, dirs_exist_ok=True)
        elif s.exists():
            shutil.copy(s, dst / f)
    out = dst / "recast_combo.mp4"
    if out.exists():
        print(f"{out} exists")
        return
    if not (dst / "head_ref.png").exists():
        import face
        face.head_reference(dst / "front.png", dst / "head_ref.png")
    up = fal_client.upload_file
    element = {"frontal_image_url": up(dst / "front.png"),
               "reference_image_urls": [up(dst / "head_ref.png"), up(dst / "back.png")]}
    args = {"video_url": up(dst / "proxy_combo.mp4"), "prompt": PROMPT, "elements": [element]}
    if tag == "o3":
        args["keep_audio"] = False
    else:
        args["resolution"] = "1080p"
    gen.status("recast", f"{MODELS[tag]}: combo orbit -> photoreal")
    r = gen.call(MODELS[tag], args)
    gen.download(r["video"]["url"], out)
    (dst / "v2v.json").write_text(json.dumps({"model": MODELS[tag], "label": LABELS[tag]}))


if __name__ == "__main__":
    main()
