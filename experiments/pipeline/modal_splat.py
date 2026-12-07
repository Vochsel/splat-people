"""Stage 2 (Modal): orbit videos -> frames -> masks -> camera poses (VGGT) -> splat (gsplat).

    uv run modal run pipeline/modal_splat.py --name alice
    uv run modal run pipeline/modal_splat.py --name alice --from-step train   # rerun later steps only

Reads out/<name>/orbit_{a,b}.mp4, writes viewer/public/splats/<name>.ply and updates manifest.json.
Everything intermediate lives on the Modal volume "splat-people" under /<name>/.

VGGT and gsplat need conflicting `pycolmap` packages, so they run in separate images.
VGGT-1B weights are non-commercial; swap to facebook/VGGT-1B-Commercial for commercial use.
"""

import json
from pathlib import Path

import modal

app = modal.App("splat-people")
vol = modal.Volume.from_name("splat-people", create_if_missing=True)
VOL = Path("/vol")

# --- images ---------------------------------------------------------------

prep_image = (
    modal.Image.from_registry("python:3.11-slim-bookworm")
    .run_commands("apt-get update && apt-get install -y ffmpeg")
    .pip_install("rembg[cpu]==2.0.67", "pillow", "numpy")
    .env({"U2NET_HOME": "/models/u2net"})
    # bake BiRefNet weights into the image so runs never depend on a GitHub download
    .run_commands("python -c \"from rembg import new_session; new_session('birefnet-general')\"")
)

pose_image = (
    modal.Image.from_registry("python:3.11-slim-bookworm")
    .run_commands("apt-get update && apt-get install -y git libgl1 libglib2.0-0")
    .pip_install(
        "torch", "torchvision",  # LightGlue pulls latest torch anyway; keep the pair matched
        "numpy==1.26.4", "pillow", "huggingface_hub", "einops", "safetensors",
        "trimesh", "scipy", "opencv-python-headless", "pycolmap==3.10.0", "pyceres==2.3",
        "hydra-core", "omegaconf", "onnxruntime", "requests", "matplotlib", "tqdm",
        "git+https://github.com/jytime/LightGlue.git#egg=lightglue",
    )
    .run_commands(
        "git clone https://github.com/facebookresearch/vggt.git /opt/vggt",
        "pip install --no-deps -e /opt/vggt",
    )
    .env({"TORCH_HOME": "/vol/_cache/torch"})
)

GSPLAT_TAG = "v1.5.3"
train_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .run_commands("apt-get update && apt-get install -y git build-essential libgl1 libglib2.0-0")
    .pip_install(
        "torch==2.4.1", "torchvision==0.19.1",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install("numpy<2", "ninja", "jaxtyping", "rich", "setuptools", "wheel")
    .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0", "MAX_JOBS": "8", "CC": "gcc", "CXX": "g++"})
    .run_commands(
        f"git clone --depth 1 --recurse-submodules --shallow-submodules --branch {GSPLAT_TAG} https://github.com/nerfstudio-project/gsplat.git /opt/gsplat",
        "cd /opt/gsplat && pip install --no-build-isolation .",
        "cd /opt/gsplat/examples && pip install --no-build-isolation -r requirements.txt",
    )
)

# --- steps ----------------------------------------------------------------


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=8, memory=16384, timeout=3600)
def prep(name: str, frames_per_clip: int = 48, clips: tuple = ("orbit_a.mp4", "orbit_b.mp4")):
    """Extract evenly spaced frames from both clips, cut out the person, composite on white."""
    import subprocess

    import numpy as np
    from PIL import Image
    from rembg import new_session, remove

    vol.reload()
    root = VOL / name
    scene = root / "scene"
    raw, rgba, images = scene / "raw", scene / "rgba", scene / "images"
    for d in (raw, rgba, images):
        subprocess.run(["rm", "-rf", str(d)])
        d.mkdir(parents=True)

    idx = 0
    for clip in clips:
        tmp = scene / "tmp"
        subprocess.run(["rm", "-rf", str(tmp)])
        tmp.mkdir()
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(root / clip), str(tmp / "%05d.png")],
            check=True,
        )
        all_frames = sorted(tmp.glob("*.png"))
        # drop the last frame: it duplicates the next clip's first frame (same keyframe)
        pick = np.linspace(0, len(all_frames) - 2, frames_per_clip).round().astype(int)
        for i in pick:
            (raw / f"{idx:04d}.png").write_bytes(all_frames[i].read_bytes())
            idx += 1
        subprocess.run(["rm", "-rf", str(tmp)])
    print(f"{idx} frames")

    session = new_session("birefnet-general")
    for f in sorted(raw.glob("*.png")):
        cut = remove(Image.open(f).convert("RGB"), session=session)  # RGBA
        cut.save(rgba / f.name)
        white = Image.new("RGB", cut.size, (255, 255, 255))
        white.paste(cut, mask=cut.split()[3])
        white.save(images / f.name)
    vol.commit()


def _cut(session, src: Path, rgba: Path, images: Path):
    from PIL import Image
    from rembg import remove

    cut = remove(Image.open(src).convert("RGB"), session=session)  # RGBA
    cut.save(rgba / src.name)
    white = Image.new("RGB", cut.size, (255, 255, 255))
    white.paste(cut, mask=cut.split()[3])
    white.save(images / src.name)


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=1800)
def extract(name: str, picks: list) -> list:
    """picks: [(clip, prefix, [video frame indices], colour or None)]. Writes scene/raw/<prefix>_0000.png...
    colour: (gain[3], offset[3]) applied to that pass, to match its colours to the body pass."""
    import numpy as np
    from PIL import Image
    import subprocess

    vol.reload()
    root = VOL / name
    scene = root / "scene"
    for d in ("raw", "rgba", "images", "sparse", "ignore"):
        subprocess.run(["rm", "-rf", str(scene / d)])
    (scene / "raw").mkdir(parents=True)
    names = []
    for clip, prefix, idx, colour in picks:
        tmp = Path("/tmp") / prefix
        tmp.mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(root / clip), str(tmp / "%05d.png")], check=True)
        frames = sorted(tmp.glob("*.png"))
        for k, i in enumerate(idx):
            n = f"{prefix}_{k:04d}.png"
            if colour:
                g, o = np.array(colour[0]), np.array(colour[1])
                a = np.asarray(Image.open(frames[i]).convert("RGB"), np.float32)
                Image.fromarray(np.clip(a * g + o, 0, 255).astype(np.uint8)).save(scene / "raw" / n)
            else:
                (scene / "raw" / n).write_bytes(frames[i].read_bytes())
            names.append(n)
    vol.commit()
    return names


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=1800)
def cutout(name: str, files: list):
    """BiRefNet cut-outs for a chunk of frames (mapped across containers in parallel)."""
    from rembg import new_session

    vol.reload()
    scene = VOL / name / "scene"
    (scene / "rgba").mkdir(exist_ok=True)
    (scene / "images").mkdir(exist_ok=True)
    session = new_session("birefnet-general")
    for f in files:
        _cut(session, scene / "raw" / f, scene / "rgba", scene / "images")
    vol.commit()


@app.function(image=pose_image, volumes={"/vol": vol}, gpu="A100-80GB", timeout=3600)
def pose(name: str):
    """VGGT -> COLMAP sparse model in scene/sparse/."""
    import subprocess

    vol.reload()
    scene = VOL / name / "scene"
    subprocess.run(["rm", "-rf", str(scene / "sparse")])
    subprocess.run(
        ["python", "demo_colmap.py", f"--scene_dir={scene}", "--shared_camera"],
        cwd="/opt/vggt",
        check=True,
    )
    vol.commit()


CROP_SCRIPT = r'''
import json, sys, numpy as np
sys.path.insert(0, "/opt/gsplat/examples")
from datasets.colmap import Parser

scene, ply_in, ply_out, meta_out = sys.argv[1:5]
min_logit = float(sys.argv[5]) if len(sys.argv) > 5 else -4.0  # sigmoid(-4) ~ 0.018
p = Parser(data_dir=scene, factor=1, normalize=True, test_every=100000)
body = np.array([not n.startswith("head_") for n in p.image_names])  # orbit used for orientation
if not body.any():  # head-only test
    body[:] = True

# person points: proxy scenes are all mesh points; VGGT scenes include white background points
pts, rgb = p.points, p.points_rgb.astype(np.float32)
proxy = any(n.startswith(("body_", "combo_")) for n in p.image_names)
person = pts if proxy else pts[rgb.sum(1) < 3 * 235]
if proxy and not any(n.startswith("body_") for n in p.image_names):
    # head-only: keep the mesh points that some camera actually sees
    seen = np.zeros(len(person), bool)
    for c2w, cid in zip(p.camtoworlds, p.camera_ids):
        K, (W, H) = p.Ks_dict[cid], p.imsize_dict[cid]
        w2c = np.linalg.inv(c2w)
        pc = person @ w2c[:3, :3].T + w2c[:3, 3]
        u, v = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        seen |= (pc[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    person = person[seen]
lo, hi = np.percentile(person, 1, 0), np.percentile(person, 99, 0)
pad = (hi - lo) * 0.08
lo, hi = lo - pad, hi + pad
center = (lo + hi) / 2

# read gsplat's binary ply (all float32 props)
with open(ply_in, "rb") as f:
    header = b""
    while not header.endswith(b"end_header\n"):
        header += f.readline()
    lines = header.decode().splitlines()
    n = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
    props = [l.split()[-1] for l in lines if l.startswith("property")]
    data = np.frombuffer(f.read(), dtype=np.float32, count=n * len(props)).reshape(n, len(props))
xyz = data[:, :3]
keep = np.all((xyz > lo) & (xyz < hi), axis=1)
# drop near-transparent splats too
op = data[:, props.index("opacity")]
keep &= op > min_logit
data = data[keep]
print(f"kept {keep.sum()} / {n} splats")
new_header = header.decode().replace(f"element vertex {n}", f"element vertex {len(data)}")
with open(ply_out, "wb") as f:
    f.write(new_header.encode())
    f.write(data.astype(np.float32).tobytes())

# viewer orientation: up = normal of the camera orbit plane, front = first camera (front.png)
cams = p.camtoworlds[body, :3, 3]
_, _, vt = np.linalg.svd(cams - cams.mean(0))
up = vt[2]
cam_up = -p.camtoworlds[body, :3, 1].mean(0)  # OpenCV: camera y points down
if up @ cam_up < 0:
    up = -up
fwd = cams[0] - center
fwd -= (fwd @ up) * up
fwd /= np.linalg.norm(fwd)
right = np.cross(up, fwd)
R = np.stack([right, up, fwd])  # rows: world -> viewer (X right, Y up, Z toward front camera)
local = (person - center) @ R.T
json.dump({
    "center": center.tolist(),
    "rotation": R.tolist(),
    "height": float(np.percentile(local[:, 1], 99) - np.percentile(local[:, 1], 1)),
    "splats": int(len(data)),
}, open(meta_out, "w"), indent=2)
'''


# Write the ply from the final checkpoint ourselves: gsplat's exporter can drop every splat when a
# handful have NaN parameters (blonde-hq2: 4 of 295k NaN -> empty ply).
EXPORT_SCRIPT = r'''
import sys, glob, numpy as np, torch
ckpt_dir, ply_out = sys.argv[1:3]
ck = sorted(glob.glob(f"{ckpt_dir}/ckpt_*_rank0.pt"), key=lambda p: int(p.split("_")[-2]))[-1]
full = torch.load(ck, map_location="cpu", weights_only=False)
sp = full["splats"]
n = sp["means"].shape[0]
if "sh0" not in sp:  # --app_opt: bake the appearance model into plain colours, as gsplat's own ply export does
    sys.path.insert(0, "/opt/gsplat/examples")
    from utils import AppearanceOptModule
    emb = full["app_module"]["embeds.weight"]
    app = AppearanceOptModule(emb.shape[0], sp["features"].shape[1], emb.shape[1], 3)
    app.load_state_dict(full["app_module"])
    with torch.no_grad():
        app.embeds.weight.data[:1] = emb.mean(0, keepdim=True)  # bake the average frame's look
        rgb = app(features=sp["features"], embed_ids=torch.zeros(1, dtype=torch.long),
                  dirs=torch.zeros_like(sp["means"][None]), sh_degree=3)
        rgb = torch.sigmoid(rgb + sp["colors"]).squeeze(0)  # [n, 3]
    sp = dict(sp, sh0=((rgb - 0.5) / 0.28209479177387814)[:, None, :], shN=torch.zeros(n, 15, 3))
cols = [sp["means"], sp["sh0"].transpose(1, 2).reshape(n, -1), sp["shN"].transpose(1, 2).reshape(n, -1),
        sp["opacities"][:, None], sp["scales"], sp["quats"]]
data = torch.cat(cols, 1).float().numpy()
ok = np.isfinite(data).all(1)
data = data[ok]
props = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
         + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
assert data.shape[1] == len(props), data.shape
head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(data)}\n"
head += "".join(f"property float {p}\n" for p in props) + "end_header\n"
with open(ply_out, "wb") as f:
    f.write(head.encode())
    f.write(data.astype("<f4").tobytes())
print(f"export: {len(data)} splats ({(~ok).sum()} non-finite dropped) from {ck}")
'''


# Patch gsplat's example trainer to use our RGBA cut-outs: each step the ground truth is composited
# onto the same random background colour as the render, so empty space must stay transparent
# (otherwise gsplat fills it with white floaters to explain the white backdrop).
GSPLAT_PATCHES = {
    "/opt/gsplat/examples/datasets/colmap.py": [(
        """        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()
""",
        """        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()
        _rgba_path = self.parser.image_paths[index].replace("/images/", "/rgba/")
        if os.path.exists(_rgba_path):
            data["rgba"] = torch.from_numpy(imageio.imread(_rgba_path)).float()
        _ign_path = self.parser.image_paths[index].replace("/images/", "/ignore/")
        if os.path.exists(_ign_path):
            data["ignore"] = torch.from_numpy(imageio.imread(_ign_path) > 127)
""",
    )],
    "/opt/gsplat/examples/simple_trainer.py": [(
        """                colors = colors + bkgd * (1.0 - alphas)
""",
        """                colors = colors + bkgd * (1.0 - alphas)
                if "rgba" in data:
                    _rgba = data["rgba"].to(device) / 255.0
                    _a = _rgba[..., 3:4]
                    pixels = _rgba[..., :3] * _a + bkgd * (1.0 - _a)
                if "ignore" in data:  # region another pass owns (head in body frames): no loss there
                    _ig = data["ignore"].to(device)[..., None]
                    pixels = torch.where(_ig, colors.detach(), pixels)
""",
    )],
}


def patch_gsplat():
    for path, edits in GSPLAT_PATCHES.items():
        src = Path(path).read_text()
        for old, new in edits:
            if new in src:
                continue
            assert src.count(old) == 1, f"patch anchor not unique/found in {path}"
            src = src.replace(old, new)
        Path(path).write_text(src)


@app.function(image=train_image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600)
def train(name: str, steps: int = 30000, depth: bool = False, app_opt: bool = False,
          mcmc: int = 0, antialiased: bool = False, dense: bool = False):
    """gsplat simple_trainer, then crop to the person and save.
    depth: gsplat's depth loss against the proxy-mesh points each image sees (proxy route).
    app_opt: per-image appearance embedding, soaks up lighting / exposure drift between video frames
    (gsplat bakes it into plain colours, SH degree 0, when it saves the PLY).
    mcmc: >0 uses gsplat's MCMC densification with this many Gaussians as the cap (sharper, fewer floaters
    than the default strategy, which stops growing early at ~150-300k on these scenes).
    NOTE: MCMC + depth loss diverges (NaN within ~20 steps: MCMC's position noise vs proxy depth).
    dense: default strategy that keeps growing: absgrad (catches fine texture), refine until 62% of steps.
    The plain default stops growing by ~step 2.5k here and ends at ~150-300k Gaussians (splotchy).
    antialiased: anti-aliased rasterisation, fewer artefacts when viewed from further away."""
    import subprocess

    vol.reload()
    patch_gsplat()
    root = VOL / name
    scene, result = root / "scene", root / "gsplat"
    subprocess.run(["rm", "-rf", str(result)])
    subprocess.run(
        [
            "python", "simple_trainer.py", "mcmc" if mcmc else "default",
            "--data_dir", str(scene),
            "--data_factor", "1",
            "--result_dir", str(result),
            "--max_steps", str(steps),
            "--save_ply", "--ply_steps", str(steps),
            "--save_steps", str(steps),
            "--eval_steps", str(steps),
            "--test_every", "100000",  # train on every frame
            "--random_bkgd",  # with the RGBA patch: forces transparent background
            "--disable_viewer", "--disable_video",
            *(["--depth_loss", "--depth_lambda", "0.02"] if depth else []),
            *(["--app_opt"] if app_opt else []),
            *(["--strategy.cap_max", str(mcmc)] if mcmc else []),
            *(["--antialiased"] if antialiased else []),
            *(["--strategy.absgrad", "--strategy.grow_grad2d", "0.0008",
               "--strategy.refine_stop_iter", str(int(steps * 0.62))] if dense and not mcmc else []),
        ],
        cwd="/opt/gsplat/examples",
        check=True,
    )
    _finish(name)


def _finish(name: str):
    """Checkpoint -> ply -> crop to the person (+ viewer orientation json)."""
    import subprocess

    root = VOL / name
    scene, result = root / "scene", root / "gsplat"
    Path("/tmp/export.py").write_text(EXPORT_SCRIPT)
    raw = result / "export.ply"
    subprocess.run(["python", "/tmp/export.py", str(result / "ckpts"), str(raw)], check=True)
    Path("/tmp/crop.py").write_text(CROP_SCRIPT)
    subprocess.run(
        ["python", "/tmp/crop.py", str(scene), str(raw), str(root / f"{name}.ply"), str(root / f"{name}.json")],
        check=True,
    )
    vol.commit()


@app.function(image=train_image, volumes={"/vol": vol}, timeout=1800)
def finish(name: str):
    """Redo export + crop from an existing checkpoint (no retraining)."""
    vol.reload()
    _finish(name)


# --- trainer v2: held-out scoring, per-frame alignment, MCMC, full SH (pipeline/train_splat.py) ---

train2_image = train_image.add_local_file(Path(__file__).parent / "train_splat.py", "/root/train_splat.py")


@app.function(image=train2_image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600)
def train2(name: str, scene_from: str = "", steps: int = 10000, cap: int = 1_000_000,
           rounds: str = "", lpips: float = 0.1, repaired_from: str = "", soft_edges: bool = False,
           anchor: float = 0.0, sh_degree: int = 0, robust: float = 0.0):
    """Train <name> on the prepared scene of <scene_from> (frames, cut-outs, cameras already on the volume).
    Writes /<name>/<name>.ply + .json and /<name>/gsplat2/{metrics.json, eval/*.jpg}."""
    import subprocess

    vol.reload()
    scene = VOL / (scene_from or name) / "scene"
    root = VOL / name
    result = root / "gsplat2"
    subprocess.run(["rm", "-rf", str(result)])
    result.mkdir(parents=True)
    subprocess.run(["python", "/root/train_splat.py", "--scene", str(scene), "--result", str(result),
                    "--steps", str(steps), "--cap", str(cap), "--rounds", rounds, "--lpips", str(lpips),
                    *(["--repaired", str(VOL / repaired_from / "repair")] if repaired_from else []),
                    *(["--soft-edges"] if soft_edges else []), "--anchor", str(anchor),
                    "--sh-degree", str(sh_degree), "--robust", str(robust)], check=True)
    _crop2(name, scene)
    vol.commit()
    return json.loads((result / "metrics.json").read_text())


@app.function(image=train2_image, volumes={"/vol": vol}, gpu="L40S", timeout=1800)
def render2(name: str, scene_from: str = ""):
    """Repair pass, step 1: render the trained v2 splat from every camera -> /<name>/repair/{renders.mp4, alpha/}."""
    import subprocess

    vol.reload()
    scene = VOL / (scene_from or name) / "scene"
    out = VOL / name / "repair"
    subprocess.run(["rm", "-rf", str(out)])
    subprocess.run(["python", "/root/train_splat.py", "--scene", str(scene), "--result", str(VOL / name / "gsplat2"),
                    "--render-to", str(out)], check=True)
    vol.commit()


def _crop2(name: str, scene: Path):
    """MCMC keeps many faint Gaussians that add up; only drop the ones it treats as dead (opacity < 0.005)."""
    import subprocess

    root = VOL / name
    Path("/tmp/crop.py").write_text(CROP_SCRIPT)
    subprocess.run(["python", "/tmp/crop.py", str(scene), str(root / "gsplat2" / "export.ply"),
                    str(root / f"{name}.ply"), str(root / f"{name}.json"), "-5.3"], check=True)


@app.function(image=train_image, volumes={"/vol": vol}, timeout=1800)
def recrop2(name: str, scene_from: str = ""):
    """Redo the crop of a v2-trainer result (no retraining)."""
    vol.reload()
    _crop2(name, VOL / (scene_from or name) / "scene")
    vol.commit()


@app.function(image=pose_image, volumes={"/vol": vol}, gpu="A100-80GB", timeout=3600)
def repose(name: str, scene_from: str, every: int = 2):
    """Cameras from the video itself: copy every <every>-th frame (+ cut-out) of <scene_from> into /<name>/scene
    and let VGGT estimate the cameras, instead of trusting the Blender proxy cameras."""
    import shutil
    import subprocess

    vol.reload()
    src, scene = VOL / scene_from / "scene", VOL / name / "scene"
    subprocess.run(["rm", "-rf", str(scene)])
    for d in ("images", "rgba"):
        (scene / d).mkdir(parents=True)
    names = sorted(f.name for f in (src / "images").glob("*.png"))[::every]
    for n in names:  # VGGT sees the full frames (with backdrop); the trainer only uses the cut-outs
        shutil.copy(src / "raw" / n, scene / "images" / n)
        shutil.copy(src / "rgba" / n, scene / "rgba" / n)
    print(f"{len(names)} frames -> VGGT")
    subprocess.run(["python", "demo_colmap.py", f"--scene_dir={scene}", "--shared_camera",
                    "--conf_thres_value", "1.0"], cwd="/opt/vggt", check=True)
    vol.commit()
    return len(names)


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=8, memory=16384, timeout=3600)
def scene_from_orbit(name: str, src: str, up: float = 1):
    """HumanOrbit result (/_humanorbit/<src>: frames + VGGT bundle-adjusted cameras) -> /<name>/scene for the v2 trainer.
    up: take the frames from the SeedVR2-upscaled set orbit/images_x<up> (made by modal_orbit.py::upres)."""
    import shutil
    import struct
    import subprocess

    from PIL import Image

    vol.reload()
    ho, scene = VOL / "_humanorbit" / src, VOL / name / "scene"
    subprocess.run(["rm", "-rf", str(scene)])
    for d in ("images", "rgba"):
        (scene / d).mkdir(parents=True)
    shutil.copytree(ho / "sparse_vggt", scene / "sparse")
    (scene / "sparse" / "points.ply").unlink(missing_ok=True)
    names = []  # frames the bundle adjustment kept
    with open(scene / "sparse" / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(64)
            n = b""
            while (c := f.read(1)) != b"\0":
                n += c
            f.read(24 * struct.unpack("<Q", f.read(8))[0])
            names.append(n.decode())
    names.sort()  # the reconstruction lists them in no particular order
    frames, ext = ho / "orbit" / "images_original", ".jpg"
    if (ho / "orbit" / "images_png").exists():  # lossless copies (HumanOrbit's own frames are JPEG quality 75)
        frames, ext = ho / "orbit" / "images_png", ".png"
    if up > 1:
        frames, ext = ho / "orbit" / f"images_x{up:g}", ".png"
    for n in names:
        img = Image.open(frames / (n.rsplit(".", 1)[0] + ext)).convert("RGB")
        img.save(scene / "images" / n, quality=97)
    # anchor: where the original image sits in frame 0. HumanOrbit crops, scales and re-centres the person, so the
    # original maps onto the first frame by scale + shift; estimate it from the two cut-outs, refine on the pixels.
    try:
        import cv2
        import numpy as np
        from rembg import new_session, remove

        first = next((x for x in names if x.startswith("000.")), None)
        if first is None:
            raise RuntimeError("the camera solve dropped the first frame")
        session = new_session("birefnet-general")
        srcim = Image.open(ho / "orbit" / "original_image.jpg").convert("RGB")
        pre = Image.open(ho / "orbit" / "preprocessed_image.jpg").convert("RGB")
        cut = remove(srcim, session=session)
        ms_, mp_ = np.asarray(cut)[..., 3] > 127, np.asarray(remove(pre, session=session))[..., 3] > 127

        def box(m):
            ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
            return xs[0], xs[-1], ys[0], ys[-1]
        sx0, sx1, sy0, sy1 = box(ms_)
        px0, px1, py0, py1 = box(mp_)
        k = (sy1 - sy0) / (py1 - py0)  # source px per preprocessed px
        warp = np.array([[k, 0, (sx0 + sx1) / 2 - k * (px0 + px1) / 2], [0, k, sy1 - k * py1]], np.float32)
        try:
            g_pre = cv2.cvtColor(np.asarray(pre), cv2.COLOR_RGB2GRAY)
            g_src = cv2.cvtColor(np.asarray(srcim), cv2.COLOR_RGB2GRAY)
            _, warp = cv2.findTransformECC(g_pre, g_src, warp, cv2.MOTION_AFFINE,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                           (ms_ * 255).astype(np.uint8), 5)  # mask is on the source image
            print("anchor: refined on pixels")
        except Exception as e:  # keep the cut-out estimate
            print(f"anchor: pixel refinement skipped ({e})")
        (scene / "anchor").mkdir()
        cut.save(scene / "anchor" / "front.png")
        (scene / "anchor" / "front.json").write_text(json.dumps({
            "frame": first, "pre_to_src": warp.tolist(), "pre_w": pre.width, "pre_h": pre.height}))
        print(f"anchor: source {srcim.size} -> frame {first}, {k:.2f} source px per frame px")
    except Exception as e:
        print(f"anchor: not made ({e})")
    if up > 1:  # preview video of the upscaled orbit for the runs page
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "16", "-pattern_type", "glob", "-i",
                        str(scene / "images" / "*.jpg"), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                        str(VOL / name / "orbit_up.mp4")], check=True)
    vol.commit()
    print(f"{len(names)} frames at {img.size}")
    return names


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=1800)
def cutout_png(name: str, files: list):
    """BiRefNet cut-outs for a few frames of /<name>/scene/images -> scene/rgba/<stem>.png.
    Mapped over many containers at once: the cut-outs were the slowest step when done in one container."""
    from PIL import Image
    from rembg import new_session, remove

    vol.reload()
    scene = VOL / name / "scene"
    session = new_session("birefnet-general")
    for f in files:
        img = Image.open(scene / "images" / f).convert("RGB")
        remove(img, session=session).save(scene / "rgba" / (f.rsplit(".", 1)[0] + ".png"))
    vol.commit()


# --- overlapping close-up orbits merged into one splat (pipeline/train_tiles.py) ---

tiles_image = train2_image.add_local_file(Path(__file__).parent / "train_tiles.py", "/root/train_tiles.py")


@app.function(image=tiles_image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600)
def merge_tiles(name: str, spec: dict, steps: int = 15000, cap: int = 1_500_000):
    """spec: {"base": run, "source": [w, h], "tiles": [{"name": run, "box": [x0, y0, x1, y1]}]}. Every run named in
    it must already have finished on Modal (orbit, cameras and its own splat)."""
    import subprocess

    def status(step, message, state="live"):
        (VOL / name).mkdir(exist_ok=True)
        (VOL / name / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))
        vol.commit()

    vol.reload()
    root = VOL / name
    result = root / "gsplat2"
    subprocess.run(["rm", "-rf", str(result)])
    result.mkdir(parents=True)
    (root / "tiles.json").write_text(json.dumps(spec))
    try:
        status("train", f"Modal L40S: aligning {len(spec['tiles'])} close-up orbits to {spec['base']}, then one splat")
        subprocess.run(["python", "/root/train_tiles.py", "--spec", str(root / "tiles.json"), "--result", str(result),
                        "--steps", str(steps), "--cap", str(cap)], check=True)
        _crop2(name, VOL / spec["base"] / "scene")
        status("done", "Splat ready (overlapping close-up orbits, cross-faded)", state="done")
    except BaseException as e:
        status("train", f"Failed: {str(e)[-400:]}", state="error")
        raise


# --- whole new route as ONE job on Modal: nothing depends on the laptop staying connected ---------------------

@app.function(image=prep_image, volumes={"/vol": vol}, timeout=8 * 3600)
def e2e(name: str, area: int = 921600, fast: bool = True, keep_bg: bool = False, up: float = 1, sh_degree: int = 0,
        steps: int = 10000, cap: int = 1_000_000, skip_orbit: bool = False, src: str = "", robust: float = 0.0):
    """src: reuse the orbit of another run (implies skip_orbit) to train a variant under a new name.
    /_humanorbit_in/<name>.png -> HumanOrbit orbit + cameras (-> SeedVR2 upscale) -> cut-outs -> splat.
    Needs both apps deployed (pipeline/remote.py does that). Progress is written to /<name>/status.json."""
    def status(step, message, state="live"):
        vol.reload()
        (VOL / name).mkdir(exist_ok=True)
        (VOL / name / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))
        vol.commit()

    try:
        if not skip_orbit and not src:
            status("recast", f"Modal A100: HumanOrbit orbit ({area:,} px per frame) + cameras")
            modal.Function.from_name("splat-people-orbit", "orbit").remote([name], fast, 81, 50, 5.0, "", keep_bg, area)
        if up > 1 and not (VOL / "_humanorbit" / (src or name) / "orbit" / f"images_x{up:g}").exists():
            status("recast", f"Modal A100: SeedVR2 {up:g}x upscale of the orbit")
            modal.Function.from_name("splat-people-orbit", "upres").remote([src or name], up)
            vol.reload()
        status("prep", "Modal: frames + cut-outs + HumanOrbit cameras")
        names = scene_from_orbit.remote(name, src or name, up)
        chunks = [names[i:i + 6] for i in range(0, len(names), 6)]
        list(cutout_png.map([name] * len(chunks), chunks))
        status("train", f"Modal L40S: v2 trainer on {len(names)} frames")
        train2.remote(name, "", steps, cap, "", 0.1, "", False, 0.0, sh_degree, robust)
        status("done", "Splat ready (HumanOrbit frames, v2 trainer)", state="done")
    except BaseException as e:
        status("train", f"Failed: {str(e)[-400:]}", state="error")
        raise


# --- local driver ---------------------------------------------------------


def fetch_result(name: str):
    """Download <name>.ply/.json from the volume into the viewer and add it to the manifest."""
    dest = Path("viewer/public/splats")
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("ply", "json"):
        with open(dest / f"{name}.{ext}", "wb") as f:
            for chunk in vol.read_file(f"/{name}/{name}.{ext}"):
                f.write(chunk)
    try:  # drop the unused colour coefficients: about a quarter of the download for the viewer
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from slim_ply import slim
        print(f"{name}.ply: {slim(dest / f'{name}.ply')}")
    except Exception as e:
        print(f"slim skipped: {e}")
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest = [m for m in manifest if m != name] + [name]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"-> {dest / name}.ply")


STEPS = ["prep", "pose", "train"]


@app.local_entrypoint()
def main(name: str, from_step: str = "upload", frames_per_clip: int = 48, steps: int = 30000,
         clips: str = "orbit_a.mp4,orbit_b.mp4"):
    """--clips recast.mp4 for a single full-360 clip (proxy pipeline), with e.g. --frames-per-clip 96."""
    clip_list = tuple(c.strip() for c in clips.split(","))
    local = Path("out") / name
    order = ["upload", *STEPS]

    def status(step, message, state="live"):
        (local / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))
    start = order.index(from_step)

    if start <= 0:
        status("upload", "Uploading videos to Modal volume")
        with vol.batch_upload(force=True) as b:
            for clip in clip_list:
                b.put_file(local / clip, f"/{name}/{clip}")
        print("uploaded videos")
    cur = order[start]
    try:
        if start <= 1:
            cur = "prep"
            status("prep", f"Modal: extracting {len(clip_list) * frames_per_clip} frames + BiRefNet cut-outs")
            prep.remote(name, frames_per_clip, clip_list)
        if start <= 2:
            cur = "pose"
            status("pose", "Modal A100: VGGT camera poses")
            pose.remote(name)
        if start <= 3:
            cur = "train"
            status("train", f"Modal L40S: gsplat training {steps} steps (~15-25 min)")
            train.remote(name, steps)
    except Exception as e:
        status(cur, f"Failed in {cur}: {str(e)[-400:]}", state="error")
        raise

    fetch_result(name)
    status("done", "Splat ready", state="done")
