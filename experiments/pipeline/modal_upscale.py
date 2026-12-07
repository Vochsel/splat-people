"""Key-pose detail test: a few frames of a HumanOrbit orbit -> ~1.5K with reference-guided image editors, which see
the ORIGINAL front image, so they can restore this person's face / hair / fabric instead of inventing a generic one.

    uv run modal run pipeline/modal_upscale.py --name ho2-nora-hi --frames 0,10,20,40

Writes /_keyup/<name>/<model>/<frame>.png on the `splat-people` volume plus scores.json:
  drift_px   how far the result moved from its input frame (optical flow, on the person). Cameras stay valid only
             if this is small.
  sharp      detail relative to the input frame (variance of the Laplacian; 1.0 = same as the input)

Models (both Apache-2.0 weights): Qwen/Qwen-Image-Edit-2511, black-forest-labs/FLUX.2-klein-4B.
"""

import json
from pathlib import Path

import modal

app = modal.App("splat-people-upscale")
vol = modal.Volume.from_name("splat-people", create_if_missing=True)
models = modal.Volume.from_name("humanorbit-models", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .run_commands("apt-get update && apt-get install -y git")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("git+https://github.com/huggingface/diffusers.git", "transformers>=4.56", "accelerate", "safetensors",
                 "sentencepiece", "protobuf", "pillow", "numpy<2", "huggingface_hub")
    .env({"HF_HOME": "/models/_cache/hf", "TORCH_HOME": "/models/_cache/torch"})
)

PROMPT = ("Restore fine photographic detail in image 1 (skin texture, individual hair strands, fabric and embroidery), "
          "using the person in image 2 as the appearance reference: same face, same hair, same clothing. Keep the "
          "pose, silhouette, framing, camera angle and plain background of image 1 exactly unchanged.")


@app.function(image=image, volumes={"/models": models, "/vol": vol}, gpu="A100-80GB", timeout=3 * 3600)
def keyup(name: str, frames: list, size: tuple = (1136, 1504), which: tuple = ("qwen", "klein")):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    vol.reload()
    orb = Path("/vol/_humanorbit") / name / "orbit"
    ref = Image.open(f"/vol/_humanorbit_in/{name}.png").convert("RGB")
    ref.thumbnail((1088, 1920))
    out = Path("/vol/_keyup") / name
    ins = {}
    for f in frames:
        src = orb / "images_png" / f"{f:03d}.png"
        ins[f] = Image.open(src if src.exists() else orb / "images_original" / f"{f:03d}.jpg").convert("RGB").resize(size, Image.LANCZOS)
        (out / "input").mkdir(parents=True, exist_ok=True)
        ins[f].save(out / "input" / f"{f:03d}.png")

    def run(tag, make):
        try:
            pipe = make()
            (out / tag).mkdir(parents=True, exist_ok=True)
            for f in frames:
                im = pipe(ins[f])
                if im.size != size:
                    im = im.resize(size, Image.LANCZOS)
                im.save(out / tag / f"{f:03d}.png")
                print(f"{tag}: frame {f} done", flush=True)
            del pipe
        except Exception as e:  # one model failing must not lose the other
            import traceback
            traceback.print_exc()
            print(f"{tag}: FAILED {type(e).__name__}: {str(e)[:300]}")
        torch.cuda.empty_cache()
        vol.commit()
        models.commit()

    if "qwen" in which:
        def make():
            from diffusers import QwenImageEditPlusPipeline
            p = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16).to("cuda")
            return lambda im: p(image=[im, ref], prompt=PROMPT, negative_prompt=" ", true_cfg_scale=4.0,
                                num_inference_steps=40, guidance_scale=1.0, width=size[0], height=size[1],
                                generator=torch.Generator("cuda").manual_seed(0)).images[0]
        run("qwen", make)
    if "klein" in which:
        def make():
            from diffusers import Flux2KleinPipeline
            p = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")
            return lambda im: p(image=[im, ref], prompt=PROMPT, width=size[0], height=size[1], num_inference_steps=4,
                                guidance_scale=1.0, generator=torch.Generator("cuda").manual_seed(0)).images[0]
        run("klein", make)

    # scores: drift from the input frame, and detail relative to it
    raft = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device="cuda").view(1, 1, 3, 3)

    def t(im):
        return torch.from_numpy(np.asarray(im)).cuda().float().permute(2, 0, 1)[None] / 255

    scores = {}
    for tag in [d.name for d in sorted(out.iterdir()) if d.is_dir() and d.name != "input"]:
        rows = []
        for f in frames:
            pth = out / tag / f"{f:03d}.png"
            if not pth.exists():
                continue
            a, b = t(ins[f]), t(Image.open(pth).convert("RGB"))
            person = (a - a[:, :, :8, :8].mean((2, 3), keepdim=True)).abs().amax(1) > 0.06  # not the backdrop
            pad = (0, (8 - size[0] % 8) % 8, 0, (8 - size[1] % 8) % 8)
            with torch.no_grad():
                fl = raft(F.pad(a, pad) * 2 - 1, F.pad(b, pad) * 2 - 1, num_flow_updates=16)[-1][:, :, :size[1], :size[0]]

            def sh(x):
                return F.conv2d(x.mean(1, keepdim=True), lap, padding=1)[0, 0][person[0]].var().item()
            rows.append({"frame": f, "drift_px": fl.norm(dim=1)[person].mean().item(), "sharp": sh(b) / max(sh(a), 1e-9)})
        if rows:
            scores[tag] = {"drift_px": float(np.mean([r["drift_px"] for r in rows])),
                           "sharp": float(np.mean([r["sharp"] for r in rows])), "frames": rows}
            print(f"{tag}: drift {scores[tag]['drift_px']:.2f} px, detail {scores[tag]['sharp']:.2f}x the input")
    (out / "scores.json").write_text(json.dumps(scores, indent=1))
    vol.commit()
    return scores


@app.local_entrypoint()
def main(name: str, frames: str = "0,10,20,40", which: str = "qwen,klein"):
    print(json.dumps(keyup.remote(name, [int(f) for f in frames.split(",")], (1136, 1504), tuple(which.split(","))), indent=1))
