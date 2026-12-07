"""The refine experiment (did NOT make it into the main route; see NOTES.md, "Refine: re-render and sharpen").

Idea: instead of generating close-ups, render the finished full-body splat from its own cameras plus zoomed views
of the head, sharpen those renders with SeedVR2, and train a new splat on them. Renders of one splat agree with
each other by construction, so nothing can drift the way it does between generated videos.

    uv run modal deploy experiments/refine/modal_refine.py
    uv run experiments/refine/refine.py walt-body --out walt-r
"""
import json
import os
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "pipeline"))
import modal_orbit as mo  # noqa: E402
import modal_splat as ms  # noqa: E402

app = modal.App("splat-people-refine")
SRC = ("modal_splat", "modal_orbit", "modal_refine")
views_image = (ms.train2_image.add_local_file(Path(__file__).parent / "render_views.py", "/root/render_views.py")
               .add_local_python_source(*SRC))
prep_image = ms.prep_image.add_local_python_source(*SRC)


# --- SeedVR2 video restoration, self-hosted (Apache-2.0; CLI from github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) ---
# Used by the refine pass on RENDERS of a splat, not on generated frames: renders already agree with each other,
# so the restorer only has to add detail, and restoring the whole orbit as one video keeps that detail steady.

SEEDVR_SHA = "4490bd1f482e026674543386bb2a4d176da245b9"
up_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update && apt-get install -y git ffmpeg libgl1 libglib2.0-0 curl")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("safetensors", "numpy", "tqdm", "psutil", "einops", "omegaconf>=2.3.0", "diffusers>=0.33.1",
                 "peft>=0.17.0", "rotary_embedding_torch>=0.5.3", "opencv-python-headless", "gguf", "matplotlib",
                 "huggingface_hub", "transformers")
    .run_commands(
        "mkdir -p /opt/seedvr2 && curl -sL --retry 5 "
        f"https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/{SEEDVR_SHA}.tar.gz"
        " | tar xz -C /opt/seedvr2 --strip-components=1",
    )
    .env({"HF_HOME": "/models/_cache/hf"})
    .add_local_python_source(*SRC)
)


@app.function(image=up_image, volumes={"/models": mo.models, "/vol": ms.vol}, gpu="A100-80GB", timeout=3 * 3600)
def restore(src: str, dst: str, factor: float = 2, model: str = "seedvr2_ema_7b_fp16.safetensors"):
    """/vol/<src> (a video) -> /vol/<dst>/NNN.png, SeedVR2 at <factor>x, the whole video at once if it fits."""
    import shutil
    import subprocess

    ms.vol.reload()
    src_p, dst_p = Path("/vol") / src, Path("/vol") / dst
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                            "stream=width,height,nb_read_frames", "-of", "csv=p=0", str(src_p)],
                           capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h, n = (int(v) for v in probe)
    for batch in (n, 41, 21):
        tmp = Path("/tmp/restore_out")
        shutil.rmtree(tmp, ignore_errors=True)
        cmd = ["python", "inference_cli.py", str(src_p), "--output", str(tmp), "--output_format", "png",
               "--model_dir", "/models/SEEDVR2", "--dit_model", model,
               "--resolution", str(int(round(min(w, h) * factor / 16) * 16)), "--batch_size", str(batch), "--seed", "0",
               "--vae_encode_tiled", "--vae_decode_tiled",
               *(["--uniform_batch_size", "--temporal_overlap", "3"] if batch < n else [])]
        print(" ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd="/opt/seedvr2").returncode == 0:
            out = sorted(tmp.rglob("*.png"))
            if len(out) == n:
                break
            print(f"got {len(out)} frames, expected {n}")
    else:
        raise RuntimeError(f"SeedVR2 failed on {src}")
    shutil.rmtree(dst_p, ignore_errors=True)
    dst_p.mkdir(parents=True)
    for k, f in enumerate(out):
        shutil.copy(f, dst_p / f"{k:03d}.png")
    mo.models.commit()
    ms.vol.commit()
    print(f"{src}: {n} frames {w}x{h} -> {dst} (batch {batch})")


# --- refine: sharpen a splat without generating anything new ---------------------------------------------------
# Render the trained splat from its orbit cameras and from a virtual orbit around the head, restore those renders
# with a video model, train a new splat on them. Every view comes from one 3D splat, so they agree; the close-ups
# need no crop of the photo, so no limb is cut off for the video model to re-imagine.

@app.function(image=views_image, volumes={"/vol": ms.vol}, gpu="L40S", timeout=1800)
def render_views(run: str, head_frac: float = 0.30, out: str = "refine", head_blur: float = 0.5):
    import subprocess

    ms.vol.reload()
    out = ms.VOL / run / out
    subprocess.run(["rm", "-rf", str(out)])
    subprocess.run(["python", "/root/render_views.py", "--scene", str(ms.VOL / run / "scene"),
                    "--ckpt", str(ms.VOL / run / "gsplat2" / "ckpts" / "final.pt"), "--out", str(out),
                    "--head-frac", str(head_frac), "--head-blur", str(head_blur)], check=True)
    ms.vol.commit()


@app.function(image=prep_image, volumes={"/vol": ms.vol}, cpu=8, memory=32768, timeout=3600)
def build_scene(run: str, new: str, factor: float = 2, groups: tuple = ("body", "head"), head_ignore: float = 0.0,
                body_src: str = "restored", head_src: str = "restored"):
    """body_src "orig": the body views are the orbit's own cut-out frames (upscaled), not restored renders.
    head_src "raw": the head views are the plain renders, not restored (a consistency test)."""
    """/<run>/refine (cams.json, alpha/, restored_{body,head}/) -> /<new>/scene, a COLMAP scene at <factor>x."""
    import struct

    import numpy as np
    from PIL import Image

    GREY = 0.8
    ms.vol.reload()
    ref = ms.VOL / run / "refine"
    cams = json.loads((ref / "cams.json").read_text())
    W, H = round(cams["W"] * factor), round(cams["H"] * factor)
    scene = ms.VOL / new / "scene"
    import shutil
    shutil.rmtree(scene, ignore_errors=True)
    for d in ("images", "rgba", "sparse", "ignore"):
        (scene / d).mkdir(parents=True, exist_ok=True)
    cams["views"] = [v for v in cams["views"] if v["name"].split("_")[0] in groups]
    orig_names = sorted(os.listdir(ms.VOL / run / "scene" / "images"))
    for v in cams["views"]:
        g, k = v["name"].split("_")
        if g == "body" and body_src == "orig":
            o = Image.open(ms.VOL / run / "scene" / "rgba" / (os.path.splitext(orig_names[int(k)])[0] + ".png"))
            o = o.convert("RGBA").resize((W, H), Image.LANCZOS)
            o.save(scene / "rgba" / f"{v['name']}.png")
            bgd = Image.new("RGBA", (W, H), (204, 204, 204, 255))
            bgd.alpha_composite(o)
            bgd.convert("RGB").save(scene / "images" / f"{v['name']}.jpg", quality=95)
            continue
        src = head_src if g == "head" else body_src
        folder = f"raw_{g}" if src == "raw" else f"restored_{g}"
        im = Image.open(ref / folder / f"{int(k):03d}.png").convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.LANCZOS)
        al = Image.open(ref / "alpha" / f"{v['name']}.png").resize((W, H), Image.BILINEAR)
        a = np.asarray(al, np.float32)[..., None] / 255
        c = np.asarray(im, np.float32) / 255
        rgb = np.clip((c - GREY * (1 - a)) / np.maximum(a, 0.05), 0, 1)  # un-composite from the grey
        rgba = np.concatenate([rgb * 255, a * 255], -1).round().astype(np.uint8)
        Image.fromarray(rgba).save(scene / "rgba" / f"{v['name']}.png")
        im.save(scene / "images" / f"{v['name']}.jpg", quality=95)
        if g == "head" and head_ignore > 0:
            # a head view cuts the torso off at its bottom edge: what it sees there is free to be explained by
            # blobs in front of the body (streaks from the side), so the body views alone teach that region
            ign = np.zeros((H, W), np.uint8)
            ign[int(H * (1 - head_ignore)):] = 255
            Image.fromarray(ign).save(scene / "ignore" / f"{v['name']}.png")

    def qvec(R):  # rotation matrix -> COLMAP (w, x, y, z)
        t = np.trace(R)
        w = np.sqrt(max(0.0, 1 + t)) / 2
        x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
        y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
        z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
        return [w, x, y, z]

    # one PINHOLE camera per distinct lens (body orbit, head telephoto)
    lenses = []
    for v in cams["views"]:
        Kv = tuple(np.round(np.array(v.get("K", cams["K"])) * np.array([[factor], [factor], [1]]), 6).ravel())
        if Kv not in lenses:
            lenses.append(Kv)
        v["cam"] = lenses.index(Kv) + 1
    with open(scene / "sparse" / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(lenses)))
        for c, Kv in enumerate(lenses):
            f.write(struct.pack("<iiQQ", c + 1, 1, W, H))
            f.write(struct.pack("<4d", Kv[0], Kv[4], Kv[2], Kv[5]))
    with open(scene / "sparse" / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cams["views"])))
        for i, v in enumerate(cams["views"]):
            w2c = np.array(v["w2c"])
            f.write(struct.pack("<i4d3di", i + 1, *qvec(w2c[:3, :3]), *w2c[:3, 3], v["cam"]))
            f.write(v["name"].encode() + b".jpg\0")
            f.write(struct.pack("<Q", 0))
    pts, rgb = np.array(cams["points"]), np.array(cams["points_rgb"]).clip(0, 255).astype(np.uint8)
    with open(scene / "sparse" / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for j, (x, c) in enumerate(zip(pts, rgb)):
            f.write(struct.pack("<Q3d3BdQii", j + 1, *x, *c, 0.0, 1, 1, 0))
    ms.vol.commit()
    print(f"{new}: {len(cams['views'])} views at {W}x{H}, {len(pts)} points")


@app.function(image=prep_image, volumes={"/vol": ms.vol}, timeout=6 * 3600)
def refine(run: str, new: str, factor: float = 2, head_frac: float = 0.30, cap: int = 1_500_000,
           steps: int = 10000):
    """<run> (a finished single-orbit splat) -> <new>: the same person, sharpened from restored renders."""
    try:
        ms._status(new, "train", "Modal L40S: rendering the splat from its orbit and around the head")
        render_views.remote(run, head_frac)
        ms._status(new, "orbit", f"Modal A100: SeedVR2 {factor:g}x restoration of the body and head renders")
        restore = restore
        calls = [restore.spawn(f"{run}/refine/{g}.mp4", f"{run}/refine/restored_{g}", factor) for g in ("body", "head")]
        for c in calls:
            c.get()
        ms._status(new, "train", "Modal: building the restored scene")
        build_scene.remote(run, new, factor)
        ms._status(new, "train", "Modal L40S: training on the restored views")
        metrics = modal.Function.from_name("splat-people", "train2").remote(new, steps=steps, cap=cap)
        ms.vol.reload()
        (ms.VOL / new / "metrics_all.json").write_text(json.dumps({new: metrics}, indent=1))
        ms.vol.commit()
        ms._status(new, "done", "Splat ready (refined)", state="done")
    except BaseException as e:
        ms._status(new, "error", f"Failed: {str(e)[-400:]}", state="error")
        raise


