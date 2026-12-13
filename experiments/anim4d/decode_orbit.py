"""Decode a captured HumanOrbit trajectory with AEON, with no diffusion fallback."""
import argparse
import json
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    from aeon4d.export import save_4dgs_checkpoint, save_static_3dgs_checkpoint
    from aeon4d.pipeline import (DEFAULT_CONFIG, DEFAULT_WAN_MODELS, load_aeon, load_config,
                                 reconstruct_4dgs, zero_dxyzt_)
    from diffusers import AutoencoderKLWan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=True)
    z, meta = payload["latents"], payload["humanorbit"]
    if list(z.shape) != meta["shape"] or z.shape[:3] != (1, 16, 21) or not z.isfinite().all():
        raise ValueError("Expected a finite 81-frame Wan 2.1 capture")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    config = load_config(DEFAULT_CONFIG)
    spec = config["stitching"]
    vae = AutoencoderKLWan.from_pretrained(DEFAULT_WAN_MODELS["i2v"], subfolder="vae",
                                           torch_dtype=torch.float32).to(device)
    mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view_as(mean)
    torch.testing.assert_close(z, payload["normalized"].float() * std + mean, atol=1e-5, rtol=1e-5)
    model = load_aeon(config, str(args.weights), device)
    ff = int(spec["ff_resolution"])
    video, views, res, gs = reconstruct_4dgs(model, vae, z.to(device),
                                             vae_resolution=int(spec["vae_resolution"]),
                                             ff_resolution=ff, device=device)
    zero_dxyzt_(gs)
    (args.output / "capture.json").write_text(json.dumps(meta, indent=2))
    # Inspect VAE parity at four azimuths before interpreting any geometry comparison.
    from PIL import Image

    for index in [0, 20, 40, 60]:
        rgb = video[0, :, index].permute(1, 2, 0).float().cpu()
        Image.fromarray(((rgb + 1) * 127.5).round().clamp(0, 255).byte().numpy()).save(
            args.output / f"decoded-{index:03d}.png")
    save_4dgs_checkpoint(str(args.output / "4dgs"), gs, res, views, ff)
    save_static_3dgs_checkpoint(str(args.output / "3dgs"), gs, res, views, ff)


if __name__ == "__main__":
    main()
