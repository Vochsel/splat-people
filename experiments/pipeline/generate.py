"""Stage 1 (fal): prompt -> front image -> back image -> two half-orbit videos.

    uv run pipeline/generate.py alice "photo of a 30 year old woman, ..."
    uv run pipeline/generate.py alice --front my_image.png   # start from your own image

Writes out/<name>/{front.png, back.png, orbit_a.mp4, orbit_b.mp4}.
orbit_a goes front -> back, orbit_b goes back -> front, so together they close the 360 loop.
Each step is skipped if its output already exists (delete the file to regenerate it).
"""

import argparse
import json
import shutil
from pathlib import Path

import fal_client
import httpx
from dotenv import load_dotenv

load_dotenv()

# Image model profiles, verified on fal.ai (Nov 2026). Each maps our request to the model's params.
# gpt: GPT Image 2.6 Flare, ~$0.04-0.05/image at high quality. nano: Nano Banana Pro, ~$0.15/image.
IMAGE_MODELS = {
    "gpt": {
        "t2i": "openai/gpt-image-2.6/flare/text-to-image",
        "edit": "openai/gpt-image-2.6/flare/edit",
        "t2i_args": {"image_size": {"width": 1088, "height": 1920}, "quality": "high",
                     "reasoning_effort": "low", "output_format": "png"},
        "edit_args": {"image_size": "auto", "quality": "high",
                      "reasoning_effort": "low", "output_format": "png"},
    },
    "nano": {
        "t2i": "fal-ai/nano-banana-pro",
        "edit": "fal-ai/nano-banana-pro/edit",
        "t2i_args": {"aspect_ratio": "9:16", "resolution": "2K", "output_format": "png"},
        "edit_args": {"aspect_ratio": "9:16", "resolution": "2K", "output_format": "png"},
    },
}
I2V_MODEL = "fal-ai/kling-video/o3/standard/image-to-video"  # or .../o3/pro/...

A_POSE = "the person stands in a relaxed A-pose, arms slightly away from the body"


GREY_BACKDROP = "Plain seamless light-grey backdrop"
# flat colour behind the person, for the HumanOrbit route: the backdrop stays in the frames, so hair is never
# cut out of one colour and pasted onto another. Pick a colour that does not occur on the person.
BACKDROPS = {
    "blue": "Perfectly flat, uniform, solid royal-blue background (#2850C8) filling the whole frame like a "
            "chroma-key screen: no floor line, no gradient, no vignette, no shadow on the background",
    "green": "Perfectly flat, uniform, solid green background (#28B43C) filling the whole frame like a "
             "chroma-key screen: no floor line, no gradient, no vignette, no shadow on the background",
    "magenta": "Perfectly flat, uniform, solid magenta background (#C828A0) filling the whole frame like a "
               "chroma-key screen: no floor line, no gradient, no vignette, no shadow on the background",
}


def style(pose: str = A_POSE, backdrop: str = "") -> str:
    """Image style suffix; `pose` replaces the default A-pose (e.g. 'she stands with one hand on her hip'),
    `backdrop` (a key of BACKDROPS) replaces the light-grey studio backdrop with a flat colour."""
    s = STYLE.replace(A_POSE, pose)
    return s.replace(GREY_BACKDROP, BACKDROPS[backdrop]) if backdrop else s


STYLE = (
    "Full-body studio photograph, the person stands in a relaxed A-pose, arms slightly away "
    "from the body, feet visible, facing the camera. Calm neutral expression, mouth closed, eyes "
    "open and relaxed, looking straight into the lens. Plain seamless light-grey backdrop, soft "
    "even diffuse lighting, no hard shadows, sharp focus, photorealistic, 85mm lens."
)

BACK_PROMPT = (
    "Show this exact same person from directly behind (back view, camera rotated 180 degrees "
    "around them). Keep the body pose IDENTICAL, as it looks from behind: every arm, hand, leg and "
    "foot in exactly the same position and at the same height, same weight shift, same head angle. "
    "Same clothing, hair, body proportions, camera height, framing, scale, lighting and plain "
    "backdrop. Photorealistic."
)

# How the 180-degree half turn is produced. "turntable" usually gives a more rigid subject:
# the person is posed like a mannequin while a platform under their feet rotates them.
MOTION_PROMPTS = {
    "turntable": (
        "Locked-off static camera. The person stands on a low, flat rotating turntable platform "
        "that smoothly spins them 180 degrees clockwise (seen from above) at a constant speed. "
        "The person is completely rigid like a mannequin: they do NOT turn themselves, feet stay "
        "planted on the platform, no stepping, no twisting, arms and head fixed, no blinking, hair "
        "and clothes perfectly still. Plain backdrop, constant even lighting."
    ),
    "orbit": (
        "The camera slowly orbits 180 degrees around the person at a constant distance and height. "
        "The person stays completely frozen like a statue: no movement, no blinking, no breathing, "
        "hair and clothes perfectly still. Plain backdrop, constant even lighting."
    ),
}


def log(update):
    if isinstance(update, fal_client.InProgress):
        for entry in update.logs or []:
            print("   ", entry["message"])


def download(url: str, dest: Path):
    with httpx.stream("GET", url, follow_redirects=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    print(f"  -> {dest}")


STATUS_DIR: Path | None = None


def status(step: str, message: str, state: str = "live"):
    if STATUS_DIR:
        (STATUS_DIR / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))


def call(model: str, args: dict) -> dict:
    print(f"[fal] {model}")
    return fal_client.subscribe(model, arguments=args, with_logs=True, on_queue_update=log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("prompt", nargs="?", help="describe the person (style suffix is added)")
    p.add_argument("--front", type=Path, help="use your own front image instead of generating")
    p.add_argument("--image-model", choices=IMAGE_MODELS, default="gpt")
    p.add_argument("--images-only", action="store_true",
                   help="stop after front/back images so you can check them before paying for video")
    p.add_argument("--motion", choices=MOTION_PROMPTS, default="turntable")
    p.add_argument("--duration", default="5", help="seconds per half orbit")
    p.add_argument("--video-model", default=I2V_MODEL)
    a = p.parse_args()
    im = IMAGE_MODELS[a.image_model]

    out = Path("out") / a.name
    out.mkdir(parents=True, exist_ok=True)
    global STATUS_DIR
    STATUS_DIR = out
    front, back = out / "front.png", out / "back.png"

    # 1. Front image
    if a.front:
        shutil.copy(a.front, front)
    elif not front.exists():
        if not a.prompt:
            p.error("give a prompt or --front")
        status("front", f"Generating front image ({im['t2i']})")
        r = call(im["t2i"], {"prompt": f"{a.prompt}. {STYLE}", **im["t2i_args"]})
        download(r["images"][0]["url"], front)

    front_url = fal_client.upload_file(front)

    # 2. Back view of the same person (end frame for clip A, start frame for clip B)
    if not back.exists():
        status("back", f"Generating back view ({im['edit']})")
        r = call(im["edit"], {"prompt": BACK_PROMPT, "image_urls": [front_url], **im["edit_args"]})
        download(r["images"][0]["url"], back)

    if a.images_only:
        status("orbit_a", "Images ready. Check them, then rerun without --images-only for video", state="idle")
        print(f"Check {front} and {back}, then rerun without --images-only.")
        return

    back_url = fal_client.upload_file(back)

    # 3. Two half orbits, start/end-frame conditioned so the loop closes
    for clip, (start, end, side) in {
        "orbit_a.mp4": (front_url, back_url, "Starts facing the camera, ends with their back to it"),
        "orbit_b.mp4": (back_url, front_url, "Starts with their back to the camera, keeps rotating the same way, ends facing it"),
    }.items():
        if (out / clip).exists():
            continue
        step = clip.removesuffix(".mp4")
        status(step, f"Generating {clip} ({a.video_model}), takes a few minutes")
        r = call(a.video_model, {
            "image_url": start,
            "end_image_url": end,
            "prompt": f"{MOTION_PROMPTS[a.motion]} {side}.",
            "duration": a.duration,
            "generate_audio": False,
        })
        download(r["video"]["url"], out / clip)

    status("upload", "Videos ready. Next: modal run pipeline/modal_splat.py", state="idle")
    print(f"\nDone. Next: uv run modal run pipeline/modal_splat.py --name {a.name}")


if __name__ == "__main__":
    main()
