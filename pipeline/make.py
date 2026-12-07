"""One person in, one Gaussian splat out.

    uv run pipeline/make.py alex "photo of a 35 year old man, short beard, navy overshirt"   # generate + start
    uv run pipeline/make.py alex "..." --images-only     # just the front image: check it before spending GPU
    uv run pipeline/make.py alex                         # then start from out/alex/front.png
    uv run pipeline/make.py alex --front my_photo.png    # or bring your own full-body photo
    uv run pipeline/sync.py --watch                      # pull progress and results

  1. front image   images.py: Vercel AI Gateway or fal (or your own photo)                    out/<name>/front.png
  2. orbits        Modal A100: HumanOrbit 720p 360 orbit + bundle-adjusted cameras. One of the whole body and
                   three of overlapping close-ups (top, middle, bottom 40% of the photo), all in parallel
  3. splats        Modal L40S: cut-outs, then the trainer on each orbit (~6 min each, in parallel)
  4. merge         the close-up splats are aligned to the full-body one and cross-faded by height
                   -> viewer/public/splats/<name>.ply  (and <name>-body.ply: the single full-body orbit)

The Modal job runs on its own: close the laptop and `sync` later. --single skips the close-ups (one orbit, one
splat: faster, softer).
"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
load_dotenv(ROOT / ".env")
import images  # noqa: E402

# Overlapping horizontal bands of the front image, as fractions of its height. Each becomes its own orbit, so
# the video model spends its 720p on 40% of the body instead of all of it. The overlap is where they cross-fade.
BANDS = {"up": (0.0, 0.4), "mid": (0.3, 0.7), "low": (0.6, 1.0)}


def tile_spec(name: str, front: Path, out: Path) -> dict:
    """Crop the bands out of the front image; returns the merge spec for modal_splat.merge_tiles."""
    im = Image.open(front).convert("RGB")
    w, h = im.size
    tiles = []
    for band, (a, b) in BANDS.items():
        box = [0, round(a * h), w, round(b * h)]
        im.crop(box).save(out / f"tile_{band}.png")
        tiles.append({"name": f"{name}-{band}", "box": box})
    return {"base": f"{name}-body", "source": [w, h], "tiles": tiles}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="a short id for this person, e.g. alex")
    p.add_argument("prompt", nargs="?", help="who to generate; the studio/A-pose style is added for you")
    p.add_argument("--pose", help="replace the default A-pose, e.g. 'he stands with his hands in his pockets'")
    p.add_argument("--front", type=Path, help="your own full-body photo instead of generating one")
    p.add_argument("--backend", choices=["gateway", "fal"], help="image backend (default: whichever key is set)")
    p.add_argument("--model", help="image model id for that backend (default: GPT Image 2.6 Flare)")
    p.add_argument("--images-only", action="store_true", help="stop after the front image")
    p.add_argument("--single", action="store_true", help="one full-body orbit only, no close-ups")
    p.add_argument("--area", type=int, default=921600,
                   help="pixels per orbit frame. 921600 (720p) was the sweet spot: larger scored worse")
    p.add_argument("--sh-degree", type=int, default=0,
                   help="0 = one colour per splat. Higher lets colour change with angle, which mostly paints the "
                        "frames' disagreements back in")
    p.add_argument("--no-deploy", action="store_true", help="the Modal apps are already deployed with this code")
    a = p.parse_args()

    out = ROOT / "out" / a.name
    out.mkdir(parents=True, exist_ok=True)
    front = out / "front.png"
    if a.front:
        Image.open(a.front).convert("RGB").save(front)
    elif not front.exists():
        if not a.prompt:
            p.error(f"give a prompt or --front (no {front} yet)")
        tmp = out / "front.download"
        used = images.generate(images.prompt_for(a.prompt, a.pose), tmp, a.backend, a.model)
        Image.open(io.BytesIO(tmp.read_bytes())).convert("RGB").save(front)
        tmp.unlink()
        (out / "prompt.json").write_text(json.dumps({"prompt": a.prompt, "pose": a.pose, "model": used}, indent=1))
    if a.images_only:
        print(f"Check {front}, then: uv run pipeline/make.py {a.name}")
        return

    import modal
    import modal_splat as ms

    spec = None if a.single else tile_spec(a.name, front, out)
    if spec:
        (out / "tiles.json").write_text(json.dumps(spec, indent=1))
    if not a.no_deploy:
        for f in ("modal_orbit.py", "modal_splat.py"):
            print(f"deploying {f}")
            subprocess.run(["uv", "run", "modal", "deploy", str(Path(__file__).parent / f)], check=True,
                           stdout=subprocess.DEVNULL)
    for f in ("metrics.json", "orbit.mp4"):
        (out / f).unlink(missing_ok=True)
    (out / "status.json").write_text(json.dumps({"step": "orbit", "state": "live", "message": "Started on Modal"}))
    with ms.vol.batch_upload(force=True) as b:
        b.put_file(out / "status.json", f"/{a.name}/status.json")  # never sync a previous run's "done"
        if spec:
            b.put_file(front, f"/_humanorbit_in/{spec['base']}.png")
            for band, t in zip(BANDS, spec["tiles"]):
                b.put_file(out / f"tile_{band}.png", f"/_humanorbit_in/{t['name']}.png")
        else:
            b.put_file(front, f"/_humanorbit_in/{a.name}.png")
    call = modal.Function.from_name("splat-people", "person").spawn(a.name, spec, a.area, True, a.sh_degree)
    (out / "run.json").write_text(json.dumps({"call": call.object_id, "spec": spec, "area": a.area,
                                              "sh_degree": a.sh_degree}, indent=1))
    print(f"started {a.name} on Modal ({call.object_id}). It runs without this computer.\n"
          f"  uv run pipeline/sync.py {a.name} --watch")


if __name__ == "__main__":
    main()
