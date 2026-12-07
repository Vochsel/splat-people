"""HumanOrbit on Modal: one image of a person -> 81-frame 360 degree orbit + cameras (VGGT with bundle adjustment).

    uv run modal run pipeline/modal_orbit.py::fetch_models            # once: Wan 2.1 I2V 480P + LoRAs -> volume
    uv run modal run pipeline/modal_orbit.py::run --names ho-maya,ho-nora

Input images are read from the `splat-people` volume at /_humanorbit_in/<name>.png; results go to
/_humanorbit/<name>/{orbit/..., sparse_vggt/}.

HumanOrbit (github.com/otiek/HumanOrbit, CVPR 2026 Findings) has no licence file and its camera step uses the
non-commercial VGGT-1B weights: fine for experiments, not for shipping.
"""

from pathlib import Path

import modal

app = modal.App("splat-people-orbit")
vol = modal.Volume.from_name("splat-people", create_if_missing=True)
models = modal.Volume.from_name("humanorbit-models", create_if_missing=True)
SHA = "7671e47ae1156ca442d467d9068230fc7044e7a1"
REPO = "/opt/HumanOrbit"
WAN = "/models/Wan2.1-I2V-14B-480P"
CK = "/models/checkpoints"
LORA_FOLDER = "https://drive.google.com/drive/folders/1sDYQLUXDkXWwuGgNGcnH0jfcfxkVKZ8u"

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.10")
    .run_commands("apt-get update && apt-get install -y git ffmpeg libgl1 libglib2.0-0 wget curl")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0",
                 index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(  # requirements_orbit.txt
        "cupy-cuda12x", "transformers==4.49.0", "controlnet-aux==0.0.7", "imageio", "imageio[ffmpeg]",
        "safetensors", "einops", "sentencepiece", "protobuf", "modelscope", "ftfy", "pynvml", "pandas",
        "accelerate", "rembg[gpu]", "sam2", "tqdm", "scipy", "opencv-python-headless",
    )
    .pip_install(  # what vggt/run_vggt_colmap_ba_uniform.py needs (subset of requirements_recon.txt)
        "Pillow", "huggingface_hub", "hydra-core", "omegaconf", "requests", "trimesh", "matplotlib",
        "pycolmap==3.10.0", "pyceres==2.3", "git+https://github.com/jytime/LightGlue.git#egg=lightglue",
        "gdown", "numpy<2",
    )
    .run_commands(
        f"mkdir -p {REPO} && curl -sL --retry 5 https://github.com/otiek/HumanOrbit/archive/{SHA}.tar.gz"
        f" | tar xz -C {REPO} --strip-components=1",
    )
    .env({"TORCH_HOME": "/models/_cache/torch", "HF_HOME": "/models/_cache/hf", "U2NET_HOME": "/models/_cache/u2net"})
    # the newest cupy needs numpy 2, pycolmap 3.10 needs numpy 1: cupy 13 works with numpy 1
    .pip_install("cupy-cuda12x==13.3.0", "numpy==1.26.4")
    .run_commands("python -c 'import cupy, rembg, sam2, pycolmap, pyceres, lightglue, torch; print(torch.__version__)'")
)


@app.function(image=image, volumes={"/models": models}, cpu=8, memory=16384, timeout=4 * 3600)
def fetch_models():
    import subprocess

    from huggingface_hub import snapshot_download

    snapshot_download("Wan-AI/Wan2.1-I2V-14B-480P", local_dir=WAN,
                      allow_patterns=["diffusion_pytorch_model-*.safetensors", "*.json", "*.pth"])
    models.commit()
    Path(CK).mkdir(parents=True, exist_ok=True)
    if not (Path(CK) / "orbit_lora_81.safetensors").exists():
        subprocess.run(["gdown", "--folder", LORA_FOLDER, "-O", CK], check=True)
    for url in ("https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
                "https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v/resolve/main/"
                "loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors"):
        dest = Path(CK) / url.rsplit("/", 1)[1]
        if not dest.exists():
            subprocess.run(["wget", "-q", "-O", str(dest), url], check=True)
    models.commit()
    subprocess.run(f"du -sh {WAN}; ls -la {CK}; find {CK} -name '*.safetensors' -o -name '*.pt' | head", shell=True)


def place_on_canvas(src_path, dst_path):
    """Our own framing for an image that is already on a flat backdrop: no cut-out and re-paste (HumanOrbit's hard
    mask leaves a rim of the old backdrop on the hair). The far background is flattened to its exact colour, the
    person is scaled and placed as HumanOrbit expects (92% of the height, feet at the bottom), and the canvas is
    kept at about source resolution so the same file can serve as the full-resolution front anchor."""
    import cv2
    import numpy as np
    from PIL import Image
    from rembg import new_session, remove

    img = Image.open(src_path).convert("RGB")
    a = np.asarray(remove(img, session=new_session("birefnet-general")))[..., 3].astype(np.float32) / 255
    rgb = np.asarray(img).astype(np.float32)
    r = max(3, round(0.006 * max(img.size)))
    near = cv2.dilate((a > 0.02).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    colour = np.median(rgb[near == 0], axis=0)  # the backdrop
    w = cv2.GaussianBlur(near.astype(np.float32), (0, 0), r)[..., None]  # 1 near the person, 0 far away
    flat = rgb * w + colour * (1 - w)
    ys, xs = np.where(a > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    aspect = min(1.10, max(0.75, bw / bh))  # HumanOrbit's own canvas rule
    out_h = int(round(bh / 0.92 / 16) * 16)
    out_w = int(round(out_h * aspect / 16) * 16)
    k = min(0.92 * out_h / bh, 0.88 * out_w / bw)
    canvas = np.empty((out_h, out_w, 3), np.float32)
    canvas[:] = colour
    scaled = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LANCZOS4)
    ox = int(round((out_w - 1) / 2 - k * (x0 + x1) / 2))  # centre the person, feet on the bottom edge
    oy = int(round(out_h - 1 - k * y1))
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw, ch = min(scaled.shape[1] - sx0, out_w - dx0), min(scaled.shape[0] - sy0, out_h - dy0)
    canvas[dy0:dy0 + ch, dx0:dx0 + cw] = scaled[sy0:sy0 + ch, sx0:sx0 + cw]
    Image.fromarray(canvas.round().clip(0, 255).astype(np.uint8)).save(dst_path)
    print(f"canvas {out_w}x{out_h}, backdrop rgb {colour.round().astype(int).tolist()}, scale {k:.2f}")


@app.function(image=image, volumes={"/models": models, "/vol": vol}, gpu="A100-80GB", timeout=3 * 3600)
def orbit(names: list, fast: bool = True, frames: int = 81, steps: int = 50, cfg: float = 5.0, bg: str = "",
          keep_bg: bool = False, area: int = 0):
    """Generate the orbit for each /_humanorbit_in/<name>.png, then solve cameras.
    fast=False: full sampler (Wan defaults: 50 steps, guidance 5) instead of the 4-step distilled LoRA.
    bg: 'r,g,b' backdrop the person is placed on instead of HumanOrbit's mid grey (hard cut-out: leaves a rim).
    keep_bg: the image was generated on a flat backdrop: keep it, with our own framing and no cut-out.
    area: pixels per frame instead of HumanOrbit's 480x832 (e.g. 921600 = 720x1280). The LoRA was trained at
    480p, so larger frames are an experiment."""
    import shutil
    import subprocess

    vol.reload()
    # work in a private folder: HumanOrbit's scripts process every folder they find, so two jobs sharing the
    # volume folder would each redo (and overwrite) the other's subject
    src, out, dest = Path("/tmp/in"), Path("/tmp/ho_out"), Path("/vol/_humanorbit")
    for d in (src, out):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
    dest.mkdir(exist_ok=True)
    for n in names:
        if keep_bg:
            place_on_canvas(f"/vol/_humanorbit_in/{n}.png", src / f"{n}.png")
        else:
            shutil.copy(f"/vol/_humanorbit_in/{n}.png", src / f"{n}.png")
    lora = next(Path(CK).rglob(f"orbit_lora_{frames}.safetensors"))
    ds = Path(f"{REPO}/DiffSynth-Studio")
    # HumanOrbit writes its frames as JPEG at quality 75 (visible blocks, which the upscaler then sharpens):
    # keep high-quality JPEGs for its own mask and camera steps, and also write lossless PNGs for us
    g = (ds / "generate_orbit.py").read_text()
    if "images_png" not in g:
        old = "            imageio.imwrite(frame_path, frame)\n"
        assert g.count(old) == 1 and "quality=5" in g
        g = g.replace(old, "            imageio.imwrite(frame_path, frame, quality=98)\n"
                           "            os.makedirs(frames_dir.replace('images_original', 'images_png'), exist_ok=True)\n"
                           "            imageio.imwrite(frame_path.replace('images_original', 'images_png')"
                           ".replace('.jpg', '.png'), frame)\n").replace("quality=5", "quality=9")
        (ds / "generate_orbit.py").write_text(g)
    if not fast:  # the script hard-codes the distilled settings (4 steps, no guidance)
        g = (ds / "generate_orbit.py").read_text()
        assert "num_inference_steps=4," in g and "cfg_scale=1.0," in g
        (ds / "generate_orbit.py").write_text(g.replace("num_inference_steps=4,", f"num_inference_steps={steps},")
                                              .replace("cfg_scale=1.0,", f"cfg_scale={cfg},"))
    if area:
        for f, old in ((ds / "generate_orbit.py", "max_area = 480 * 832"), (ds / "image_utils.py", "target_area=480*832")):
            t = f.read_text()
            assert t.count(old) == 1, old
            f.write_text(t.replace(old, old.split("=")[0] + f"={area}"))
    if bg:
        r, gr, b = (int(v) for v in bg.split(","))
        u = (ds / "image_utils.py").read_text()
        for old, new in (("value=(bg_gray, bg_gray, bg_gray),", f"value=({b}, {gr}, {r}),"),
                         ("out_img = np.full((out_h, out_w, 3), bg_gray, dtype=np.uint8)",
                          f"out_img = np.full((out_h, out_w, 3), ({b}, {gr}, {r}), dtype=np.uint8)"),
                         ("out_img[out_mask == 0] = bg_gray", f"out_img[out_mask == 0] = ({b}, {gr}, {r})")):
            assert u.count(old) == 1, old
            u = u.replace(old, new)
        (ds / "image_utils.py").write_text(u)
    subprocess.run(["python", "generate_orbit.py", "--image_dir", str(src), "--output_dir", str(out),
                    *([] if keep_bg else ["--remove_bg"]), *(["--use_lightx2v"] if fast else []), "--model_path", WAN, "--lora_path", str(lora),
                    "--lightx2v_path", f"{CK}/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors",
                    "--sam2_path", f"{CK}/sam2.1_hiera_tiny.pt"], cwd=f"{REPO}/DiffSynth-Studio", check=True)
    subprocess.run(["python", "run_vggt_colmap_ba_uniform.py", "--input_dir", str(out), "--shared_camera"],
                   cwd=f"{REPO}/vggt", check=True)
    for n in names:
        shutil.rmtree(dest / n, ignore_errors=True)
        shutil.copytree(out / n, dest / n)
    vol.commit()
    subprocess.run(f"ls {dest}/{names[0]} {dest}/{names[0]}/orbit", shell=True)


# --- SeedVR2 video upscale, self-hosted (Apache-2.0; CLI from github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) ---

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
)


@app.function(image=up_image, volumes={"/models": models, "/vol": vol}, gpu="A100-80GB", timeout=3 * 3600)
def upres(names: list, factor: float = 2, model: str = "seedvr2_ema_7b_fp16.safetensors"):
    """Upscale each orbit as ONE video (so the views keep agreeing) -> /_humanorbit/<name>/orbit/images_x<factor>/NNN.png
    factor may be fractional, e.g. 1.5 takes a 720p orbit (848x1120) to about 1272x1680."""
    import shutil
    import subprocess

    vol.reload()
    for n in names:
        orb = Path("/vol/_humanorbit") / n / "orbit"
        lossless = (orb / "images_png").exists()
        frames = sorted((orb / "images_png").glob("*.png")) if lossless else sorted((orb / "images_original").glob("*.jpg"))
        from PIL import Image
        w, h = Image.open(frames[0]).size
        src = Path(f"/tmp/{n}.mp4")  # near-lossless video of the original frames
        pat = str(orb / "images_png" / "%03d.png") if lossless else str(orb / "images_original" / "%03d.jpg")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "16", "-i", pat,
                        "-c:v", "libx264", "-crf", "1", "-pix_fmt", "yuv444p", str(src)], check=True)
        dst = orb / f"images_x{factor:g}"
        ok = False
        for batch in (81, 41, 21):  # whole shot in one batch if it fits in memory
            tmp = Path(f"/tmp/{n}_out")
            shutil.rmtree(tmp, ignore_errors=True)
            cmd = ["python", "inference_cli.py", str(src), "--output", str(tmp), "--output_format", "png",
                   "--model_dir", "/models/SEEDVR2", "--dit_model", model, "--resolution", str(int(round(min(w, h) * factor / 16) * 16)),
                   "--batch_size", str(batch), "--seed", "0", "--vae_encode_tiled", "--vae_decode_tiled",
                   *(["--uniform_batch_size", "--temporal_overlap", "3"] if batch < len(frames) else [])]
            print(" ".join(cmd), flush=True)
            if subprocess.run(cmd, cwd="/opt/seedvr2").returncode == 0:
                out = sorted(tmp.rglob("*.png"))
                if len(out) == len(frames):
                    ok = True
                    break
                print(f"got {len(out)} frames, expected {len(frames)}")
        if not ok:
            raise RuntimeError(f"SeedVR2 failed for {n}")
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir()
        for k, f in enumerate(out):
            shutil.copy(f, dst / f"{k:03d}.png")
        print(f"{n}: {len(out)} frames at {Image.open(out[0]).size} (batch {batch})")
        models.commit()
        vol.commit()


@app.local_entrypoint()
def run(names: str, fast: bool = True, frames: int = 81, up: int = 2):
    """Orbit + cameras, then the upscale, in one go."""
    orbit.remote(names.split(","), fast, frames)
    if up > 1:
        upres.remote(names.split(","), up)


@app.local_entrypoint()
def test(names: str, fast: bool = True, bg: str = "", steps: int = 50, cfg: float = 5.0, keep_bg: bool = False,
         area: int = 0):
    """Orbit + cameras only, with the full sampler (--no-fast), a pasted backdrop (--bg r,g,b), or the image's own
    flat backdrop kept (--keep-bg)."""
    orbit.remote(names.split(","), fast, 81, steps, cfg, bg, keep_bg, area)


@app.local_entrypoint()
def up_only(names: str, up: int = 2):
    upres.remote(names.split(","), up)
