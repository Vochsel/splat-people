"""HumanOrbit on Modal: one image of a person -> 81-frame 360 degree orbit + cameras (VGGT with bundle adjustment).

    uv run modal run pipeline/modal_orbit.py::fetch_models     # once: Wan 2.1 I2V 480P + LoRAs -> volume (~70 GB)

pipeline/make.py calls `orbit` for you. Input images are read from the `splat-people` volume at
/_humanorbit_in/<name>.png; results go to /_humanorbit/<name>/{orbit/..., sparse_vggt/}.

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


@app.local_entrypoint()
def test(names: str, fast: bool = True, keep_bg: bool = False, area: int = 921600):
    """Orbit + cameras only, for images already uploaded to /_humanorbit_in/."""
    orbit.remote(names.split(","), fast, 81, 50, 5.0, "", keep_bg, area)


# --- Wan 2.2 orbits ---------------------------------------------------------------------------------------------
# The same job as `orbit`, with the video made by Wan 2.2 I2V A14B + an orbit LoRA instead of HumanOrbit's Wan 2.1
# LoRA. HumanOrbit's own preprocessing, SAM 2 masks and VGGT camera solve stay, so the two compare directly and the
# splat side (modal_splat.py) doesn't change. Works on objects too: nothing here is specific to people.
#
#     uv run modal run pipeline/modal_orbit.py::fetch_wan22                   # once: ~130 GB to the models volume
#     uv run modal run pipeline/modal_orbit.py::test22 --names ben-w22 --lora orbit

WAN22 = "/models/Wan2.2-I2V-A14B-Diffusers"
W22_LORAS = "/models/wan22_loras"
STAGE = "/vol/_orbit22"
# name -> (repo, high-noise file, low-noise file, trigger prompt)
LORAS = {
    # a camera orbit (ostris, Apache-2.0)
    "orbit": ("ostris/wan22_i2v_14b_orbit_shot_lora", "wan22_14b_i2v_orbit_high_noise.safetensors",
              "wan22_14b_i2v_orbit_low_noise.safetensors",
              "orbit 360. The camera makes one smooth, complete 360 degree orbit around the {subject}, which stays "
              "perfectly still in the same pose. Plain studio backdrop, even lighting."),
    # the subject turns on the spot (artificialguybr / Redmond, CC0)
    "rotate": ("artificialguybr/360Rotation-Redmond-WAN2-I2V-14B", "[WAN2.2]360Rotation_Redmond_high_noise.safetensors",
               "[WAN2.2]360Rotation_Redmond_low_noise.safetensors",
               "360 Rotation. The {subject} turns one full, smooth 360 degree rotation in place, holding the same "
               "pose. The camera stays still. Plain studio backdrop, even lighting."),
}
LIGHTNING = ("lightx2v/Wan2.2-Lightning", "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
             "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors")
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
            "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
            "背景人很多，倒着走")

wan22_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.8.0", "diffusers==0.43.0", "transformers>=5.0", "huggingface_hub>=1.32", "peft>=0.17", "accelerate>=1.0",
                 "ftfy", "sentencepiece", "protobuf", "imageio", "imageio-ffmpeg", "huggingface_hub", "pillow",
                 "numpy")
    .env({"HF_HOME": "/models/_cache/hf"})
)


@app.function(image=wan22_image, volumes={"/models": models}, cpu=8, memory=32768, timeout=6 * 3600)
def fetch_wan22():
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download("Wan-AI/Wan2.2-I2V-A14B-Diffusers", local_dir=WAN22, ignore_patterns=["assets/*", "examples/*"])
    models.commit()
    for repo, *files in [LIGHTNING, *(v[:3] for v in LORAS.values())]:
        for f in files:
            hf_hub_download(repo, f, local_dir=f"{W22_LORAS}/{repo.split('/')[1]}")
    models.commit()


@app.function(image=image, volumes={"/models": models, "/vol": vol}, cpu=8, memory=16384, timeout=1800)
def prep22(names: list):
    """HumanOrbit's own preprocessing (cut-out, centred, feet at the bottom, on its grey) -> /vol/_orbit22/<name>."""
    import shutil
    import subprocess

    vol.reload()
    src = Path("/tmp/in")
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir()
    for n in names:
        shutil.rmtree(f"{STAGE}/{n}", ignore_errors=True)
        shutil.copy(f"/vol/_humanorbit_in/{n}.png", src / f"{n}.png")
    subprocess.run(["python", "-c", "import argparse, image_utils; image_utils.preprocess(argparse.Namespace("
                    f"image_dir='{src}', output_dir='{STAGE}', remove_bg=True))"],
                   cwd=f"{REPO}/DiffSynth-Studio", check=True)
    vol.commit()


@app.function(image=wan22_image, volumes={"/models": models, "/vol": vol}, gpu="A100-80GB", memory=196608,
              timeout=2 * 3600)
def video22(names: list, lora: str = "orbit", subject: str = "person", area: int = 921600, frames: int = 81,
            steps: int = 4, fast: bool = True, lora_scale: float = 1.0):
    """Wan 2.2 I2V A14B + an orbit LoRA: /vol/_orbit22/<name>/orbit/preprocessed_image.jpg -> 81 frames.
    fast: the Lightning 4-step LoRAs (guidance 1). Otherwise 40 steps at guidance 3.5."""
    import imageio
    import numpy as np
    import torch
    from diffusers import WanImageToVideoPipeline
    from PIL import Image

    vol.reload()
    pipe = WanImageToVideoPipeline.from_pretrained(WAN22, torch_dtype=torch.bfloat16)
    repo, hi, lo, prompt = LORAS[lora]
    adapters, weights = [], []

    def add(repo, hi, lo, name, w):
        d = f"{W22_LORAS}/{repo.split('/')[1]}"
        pipe.load_lora_weights(d, weight_name=hi, adapter_name=name)
        pipe.load_lora_weights(d, weight_name=lo, adapter_name=f"{name}_2", load_into_transformer_2=True)
        adapters.extend([name, f"{name}_2"])
        weights.extend([w, w])

    add(repo, hi, lo, lora, lora_scale)
    if fast:
        add(*LIGHTNING, "lightning", 1.0)
    pipe.set_adapters(adapters, adapter_weights=weights)
    print("adapters:", pipe.get_list_adapters())
    pipe.enable_model_cpu_offload()
    g = 1.0 if fast else 3.5
    for n in names:
        orbit = Path(f"{STAGE}/{n}/orbit")
        img = Image.open(orbit / "preprocessed_image.jpg").convert("RGB")
        aspect = img.height / img.width
        h = round(np.sqrt(area * aspect) / 16) * 16
        w = round(np.sqrt(area / aspect) / 16) * 16
        out = pipe(image=img.resize((w, h), Image.LANCZOS), prompt=prompt.format(subject=subject),
                   negative_prompt=NEGATIVE, height=h, width=w, num_frames=frames, num_inference_steps=40 if not fast
                   else steps, guidance_scale=g, guidance_scale_2=g,
                   generator=torch.Generator("cpu").manual_seed(0)).frames[0]
        video = [(np.clip(f, 0, 1) * 255).round().astype(np.uint8) for f in out]
        for d in ("images_original", "images_png"):
            (orbit / d).mkdir(exist_ok=True)
        for i, f in enumerate(video):
            imageio.imwrite(orbit / "images_original" / f"{i:03d}.jpg", f, quality=98)
            imageio.imwrite(orbit / "images_png" / f"{i:03d}.png", f)
        imageio.mimwrite(orbit / "results_original.mp4", video, fps=16, quality=9)
        print(f"{n}: {len(video)} frames at {w}x{h}")
    vol.commit()


@app.function(image=image, volumes={"/models": models, "/vol": vol}, gpu="A100-80GB", timeout=3600)  # VGGT tracking on 81 frames needs >48 GB
def finish22(names: list):
    """HumanOrbit's SAM 2 masks and VGGT + bundle-adjusted cameras on the Wan 2.2 frames -> /vol/_humanorbit/<name>."""
    import shutil
    import subprocess

    vol.reload()
    out = Path("/tmp/ho_out")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    for n in names:
        shutil.copytree(f"{STAGE}/{n}", out / n)
    subprocess.run(["python", "-c", "import argparse, image_utils; image_utils.postprocess(argparse.Namespace("
                    f"output_dir='{out}', sam2_path='{CK}/sam2.1_hiera_tiny.pt'))"],
                   cwd=f"{REPO}/DiffSynth-Studio", check=True)
    subprocess.run(["python", "run_vggt_colmap_ba_uniform.py", "--input_dir", str(out), "--shared_camera"],
                   cwd=f"{REPO}/vggt", check=True)
    dest = Path("/vol/_humanorbit")
    dest.mkdir(exist_ok=True)
    for n in names:
        shutil.rmtree(dest / n, ignore_errors=True)
        shutil.copytree(out / n, dest / n)
    vol.commit()


@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600)
def orbit22(names: list, lora: str = "orbit", subject: str = "person", area: int = 921600, fast: bool = True):
    """The whole Wan 2.2 orbit: prep (CPU) -> video (A100) -> masks + cameras (A100). Same outputs as `orbit`."""
    prep22.remote(names)
    video22.remote(names, lora, subject, area, fast=fast)
    finish22.remote(names)


@app.local_entrypoint()
def test22(names: str, lora: str = "orbit", subject: str = "person", area: int = 921600, video_only: bool = False,
           fast: bool = True, skip_prep: bool = False):
    """Wan 2.2 orbit (+ cameras) for images already uploaded to /_humanorbit_in/."""
    ns = names.split(",")
    if video_only:
        if not skip_prep:
            prep22.remote(ns)
        video22.remote(ns, lora, subject, area, fast=fast)
    else:
        orbit22.remote(ns, lora, subject, area, fast)


@app.local_entrypoint()
def cams22(names: str):
    """Only the masks + cameras step, for Wan 2.2 frames already in /_orbit22/."""
    finish22.remote(names.split(","))


# --- HD experiment: an orbit pinned to extra views at set frames --------------------------------------------

KEYED_GEN = r'''
import json, os, sys
import numpy as np, imageio, torch
from PIL import Image
from wan_utils import load_model_lightx2v, load_image
from diffsynth import save_video
import diffsynth.pipelines.wan_video_new_lightx2v as W

cfg = json.load(open("/tmp/keyed.json"))
KEYS = {int(k): Image.open(p).convert("RGB") for k, p in cfg["keys"].items()}

def process(self, pipe, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
    """HumanOrbit's image conditioning, with more pinned frames: the first frame as usual, plus each keyframe
    written into the conditioning video and unmasked at its frame (the same mechanism as Wan's end frame)."""
    if input_image is None:
        return {}
    pipe.load_models_to_device(self.onload_model_names)
    image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
    clip_context = pipe.image_encoder.encode_image([image])
    msk = torch.zeros(1, num_frames, height // 8, width // 8, device=pipe.device)
    msk[:, 0] = 1
    vae_input = torch.zeros(3, num_frames, height, width, device=image.device, dtype=image.dtype)
    vae_input[:, 0] = image[0]
    for f, k in KEYS.items():
        vae_input[:, f] = pipe.preprocess_image(k.resize((width, height))).to(pipe.device)[0]
        msk[:, f] = 1
    msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, height // 8, width // 8).transpose(1, 2)[0]
    y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device,
                        tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
    y = torch.concat([msk, y.to(dtype=pipe.torch_dtype, device=pipe.device)]).unsqueeze(0)
    return {"clip_feature": clip_context.to(dtype=pipe.torch_dtype, device=pipe.device),
            "y": y.to(dtype=pipe.torch_dtype, device=pipe.device)}

W.WanVideoUnit_ImageEmbedder.process = process
pipe = load_model_lightx2v(model_path=cfg["model"], lightx2v_path=cfg["lightx2v"], lora_path=cfg["lora"], alpha_lightx2v=1)
d = cfg["out"]
image = load_image(os.path.join(d, "preprocessed_image.jpg"))
w, h = image.size
out_h, out_w = round(np.sqrt(cfg["area"] * h / w)), round(np.sqrt(cfg["area"] * w / h))
video = pipe(
    prompt="The camera performs an 0rb4it 360 degree orbit around the person while they remain in the same pose.",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    input_image=image, seed=0, tiled=True, width=out_w, height=out_h, num_frames=81,
    num_inference_steps=4, cfg_scale=1.0)
os.makedirs(os.path.join(d, "images_original"), exist_ok=True)
os.makedirs(os.path.join(d, "images_png"), exist_ok=True)
for i, fr in enumerate(video):
    fr = np.array(fr)
    imageio.imwrite(os.path.join(d, "images_original", f"{i:03d}.jpg"), fr, quality=98)
    imageio.imwrite(os.path.join(d, "images_png", f"{i:03d}.png"), fr)
save_video(video, os.path.join(d, "results_original.mp4"), fps=16, quality=9)
print(f"keyed orbit: {len(video)} frames at {out_w}x{out_h}, keys at {sorted(KEYS)}")
'''


@app.function(image=image, volumes={"/models": models, "/vol": vol}, gpu="A100-80GB", timeout=3 * 3600)
def orbit_keyed(name: str, src: str, keys: str, area: int = 921600):
    """Re-run /_humanorbit/<src>'s orbit (same input image, same 4-step settings) with /vol/_hd/<keys>/<frame>.png
    pinned at those frames, then SAM 2 masks + VGGT cameras -> /vol/_humanorbit/<name>."""
    import json
    import shutil
    import subprocess

    vol.reload()
    out = Path("/tmp/ho_out")
    shutil.rmtree(out, ignore_errors=True)
    d = out / name / "orbit"
    d.mkdir(parents=True)
    for f in ("original_image.jpg", "preprocessed_image.jpg"):
        shutil.copy(f"/vol/_humanorbit/{src}/orbit/{f}", d / f)
    kd = Path("/vol/_hd") / keys
    keyfiles = {p.stem: str(p) for p in sorted(kd.glob("[0-9][0-9][0-9].png"))}
    lora = next(Path(CK).rglob("orbit_lora_81.safetensors"))
    Path("/tmp/keyed.json").write_text(json.dumps({
        "keys": keyfiles, "model": WAN, "lora": str(lora), "area": area, "out": str(d),
        "lightx2v": f"{CK}/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors"}))
    ds = f"{REPO}/DiffSynth-Studio"
    Path(ds, "keyed_gen.py").write_text(KEYED_GEN)
    subprocess.run(["python", "keyed_gen.py"], cwd=ds, check=True)
    subprocess.run(["python", "-c", "import argparse, image_utils; image_utils.postprocess(argparse.Namespace("
                    f"output_dir='{out}', sam2_path='{CK}/sam2.1_hiera_tiny.pt'))"], cwd=ds, check=True)
    subprocess.run(["python", "run_vggt_colmap_ba_uniform.py", "--input_dir", str(out), "--shared_camera"],
                   cwd=f"{REPO}/vggt", check=True)
    dest = Path("/vol/_humanorbit") / name
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(out / name, dest)
    vol.commit()


@app.local_entrypoint()
def keyed_test(name: str = "ben-keyed", src: str = "ben-body", keys: str = "ben-keys"):
    orbit_keyed.remote(name, src, keys)
    print("orbit + cameras done:", name)
