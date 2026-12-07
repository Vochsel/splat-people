"""One command: prompt -> photoreal Gaussian splat, via a 3D proxy (no AI-guessed camera motion).

    uv run pipeline/make.py alice "photo of a 30 year old woman, ..." [--quality fast|high]
    uv run pipeline/make.py alice --front my_photo.png --quality high
    uv run pipeline/make.py alice "..." --images-only        # stop after front/back to check them
    uv run pipeline/make.py alice --drop "head:3-9"          # also leave out these frames by hand

  1. fal   GPT Image 2.6        front.png, back.png
  2. fal   Rodin                proxy.glb  (rigid 3D stand-in of the person)
  3. local Blender              exact camera orbit renders of the proxy (+ cameras.json)
                                high: one continuous shot, head orbit -> dolly out -> body orbit,
                                starting at the back of the head, near-shadowless light
  3b. fal  guide (optional)     8 proxy views in one grid -> one image edit -> consistent photos,
                                projected onto the proxy (--guide combo); tends to bake in the proxy look
  4. fal   H3 Recast            proxy orbit -> photoreal video, same geometry and camera
                                (one video for head + body: no seam, one identity, one lighting)
  5. local face check           MediaPipe drops frames where they blink or the expression changes
     local cameras              Blender cameras + mesh points (+ depth targets) -> COLMAP sparse,
                                head masks for body frames, head -> body colour match
  6. Modal cut-outs (parallel)  BiRefNet on every frame
  7. Modal gsplat (L40S)        train, crop, download to viewer/public/splats/

Quality presets (see QUALITY):
  fast  body orbit at 768P, 96 frames, 15k steps                          ~ $3
  high  one 14 s head+body shot at 1080P, 240 frames, depth loss, per-frame appearance,
        30k steps                                                          ~ $10
  --split  the older separate body + head orbits (two recasts, head masks, colour match)

Every step is skipped if its output already exists, so reruns resume (delete a file to redo it).
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import fal_client
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import generate as gen  # noqa: E402  (image prompts, fal helpers)

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
RODIN = "fal-ai/hyper3d/rodin"
RECAST = "minimax/h3-max/recast"

QUALITY = {
    "fast": dict(recast="768P", render=(720, 1280), frames=96, head=False, depth=False,
                 steps=15000, rodin="medium", realism=False, guide=()),
    "high": dict(recast="1080P", render=(1080, 1920), frames=240, head=True, depth=True,
                 steps=30000, rodin="high", realism=True, guide=(), combo=True, app_opt=True),
}
ORBIT_FRAMES, FPS = 144, 24  # 6 s render: recast needs >= 5 s of video
TRANS_FRAMES = 48  # combo: 2 s dolly out; 2*144+48 = 336 frames = 14 s (recast: one shot <= 15 s)

# The person must be frozen: any blink, smile change or head motion breaks multi-view consistency.
# Don't ask for a "neutral" expression: if the reference photo smiles, that makes the face change
# mid-video. Ask to hold the reference expression instead.
FROZEN = (
    "The person is completely frozen, like a photograph or a wax figure. Only the camera moves. "
    "The facial expression is exactly the one in the reference photo and identical in every frame. "
    "The eyes are open exactly as wide as in the reference photo in every frame, gaze fixed straight "
    "ahead in the direction the head faces; whenever the face turns away and comes back into view "
    "it is exactly the same face with the same open eyes. No blinking, no squinting, no closing or "
    "widening of the eyes, mouth does not move, no change of smile, no breathing, head, hair and "
    "clothes perfectly still."
)
# the recast relights the face between its appearances; ask for one fixed, flat lighting
STEADY_LIGHT = (
    "Plain seamless light-grey studio backdrop. Flat, even, shadowless studio lighting that is "
    "identical in every frame: the light on the face never changes, no flicker, no exposure or "
    "colour change."
)
# for a guided (painted) proxy: the figure already shows the face, eyes and hair to keep
GUIDED_PROMPT = (
    "This is a rough textured 3D render of a real person. Turn it into a clean photorealistic video "
    "of the person in the reference photo: same face, eyes, hair strands and clothing as painted on "
    "the figure. Fix any smears, seams or stretched texture. Keep the camera motion, framing, pose "
    f"and silhouette exactly as in the video. {FROZEN} Eyes keep looking straight ahead in the "
    "direction the head faces. Plain seamless light-grey studio backdrop, soft even lighting that "
    "does not change."
)
RECAST_PROMPT = {
    "combo": "Turn the grey 3D figure into the real person from the reference photo, photorealistic, "
             "same face, hair and clothing. The camera circles a close-up of the head, then pulls "
             "back while still circling to show the whole body. Keep the camera motion, framing, "
             f"pose and silhouette exactly as in the video. {FROZEN} {STEADY_LIGHT}",
    "body": "Turn the grey 3D figure into the real person from the reference photo, photorealistic. "
            "Keep the camera motion, framing, body pose and silhouette exactly as in the video. "
            f"{FROZEN} Plain seamless light-grey studio backdrop, soft even lighting.",
    "head": "Turn the grey 3D figure into the real person from the reference photo: a photorealistic "
            "close-up of their head and shoulders, same face, hair and clothing. Keep the camera "
            f"motion, framing, pose and silhouette exactly as in the video. {FROZEN} Plain seamless "
            "light-grey studio backdrop, soft even lighting.",
}


def sh(*cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def n_frames(video: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("prompt", nargs="?", help="describe the person (style suffix is added)")
    p.add_argument("--front", type=Path, help="use your own front image")
    p.add_argument("--quality", choices=QUALITY, default="high")
    p.add_argument("--image-model", choices=gen.IMAGE_MODELS, default="gpt")
    p.add_argument("--images-only", action="store_true", help="stop after front/back images")
    p.add_argument("--pose", help="pose for the generated image instead of the A-pose, "
                   "e.g. 'the person stands with one hand on the hip, weight on one leg'")
    p.add_argument("--trainer", choices=["v2", "v1"], default="v2",
                   help="v2: pipeline/train_splat.py (held-out scores, MCMC, full SH). v1: gsplat simple_trainer")
    p.add_argument("--drop", default="", help="recast frames to leave out, e.g. 'head:3-9,124-131' "
                   "(blinks or expression changes the model added; check the videos)")
    p.add_argument("--local-only", action="store_true", help="stop before Modal (check frames, masks)")
    p.add_argument("--guide", help="passes to paint before recast, e.g. 'head' or 'head,body' "
                   "or '' for none (default: quality preset)")
    p.add_argument("--no-face-check", action="store_true", help="keep blink / expression frames")
    p.add_argument("--only", choices=["body", "head", "combo"], help="train on a single pass (test)")
    p.add_argument("--frames", type=int, help="frames to train on (default: quality preset; combo shot has 336)")
    p.add_argument("--steps", type=int, help="training steps (default: quality preset)")
    p.add_argument("--mcmc", type=int, default=0, metavar="N",
                   help="MCMC densification capped at N Gaussians, e.g. 1500000 (sharper than the default)")
    p.add_argument("--antialiased", action="store_true", help="anti-aliased rasterisation")
    p.add_argument("--dense", action="store_true",
                   help="keep growing Gaussians (absgrad, longer refine): more detail, less splotchy")
    p.add_argument("--no-app-opt", action="store_true", help="turn off per-frame appearance correction")
    p.add_argument("--split", action="store_true",
                   help="separate body + head orbits instead of the one combo shot")
    a = p.parse_args()
    q = dict(QUALITY[a.quality])
    if a.frames:
        q["frames"] = a.frames
    if a.steps:
        q["steps"] = a.steps
    if a.no_app_opt:
        q["app_opt"] = False
    q["mcmc"], q["antialiased"], q["dense"] = a.mcmc, a.antialiased, a.dense
    if a.mcmc and q["depth"]:
        p.error("--mcmc diverges with the depth loss (NaN in ~20 steps); use --dense instead")
    im = gen.IMAGE_MODELS[a.image_model]

    out = Path("out") / a.name
    out.mkdir(parents=True, exist_ok=True)
    gen.STATUS_DIR = out
    status = gen.status
    front, back = out / "front.png", out / "back.png"
    if q.get("combo") and not a.split:
        passes = ["combo"]
    else:
        passes = ["body", "head"] if q["head"] else ["body"]
    if a.only:
        passes = [a.only]
    files = {  # pass -> (render dir, proxy video, recast video)
        "body": (out / "proxy_render", out / "proxy_turntable.mp4", out / "recast.mp4"),
        "head": (out / "proxy_render_head", out / "proxy_head.mp4", out / "recast_head.mp4"),
        "combo": (out / "proxy_render_combo", out / "proxy_combo.mp4", out / "recast_combo.mp4"),
    }

    def orbit_args(ps):
        extra = ["--trans", TRANS_FRAMES, "--start", 180, "--flat"] if ps == "combo" else []
        return ["--frames", ORBIT_FRAMES, "--w", w, "--h", h, "--focus", ps, *extra]
    (out / "quality.json").write_text(json.dumps({"quality": a.quality, **q}))

    # 1. images
    if a.front:
        shutil.copy(a.front, front)
    elif not front.exists():
        if not a.prompt:
            p.error("give a prompt or --front")
        status("front", f"Generating front image ({im['t2i']})")
        r = gen.call(im["t2i"], {"prompt": f"{a.prompt}. {gen.style(a.pose) if a.pose else gen.STYLE}",
                                      **im["t2i_args"]})
        gen.download(r["images"][0]["url"], front)
    urls = {}

    def url(path: Path) -> str:  # upload lazily: a resumed run may not need fal at all
        if path not in urls:
            urls[path] = fal_client.upload_file(path)
        return urls[path]

    if not back.exists():
        status("back", f"Generating back view ({im['edit']})")
        r = gen.call(im["edit"], {"prompt": gen.BACK_PROMPT, "image_urls": [url(front)], **im["edit_args"]})
        gen.download(r["images"][0]["url"], back)
    if a.images_only:
        status("proxy", "Images ready. Check them, then rerun without --images-only", state="idle")
        return

    # 2. 3D proxy
    if not (out / "proxy.glb").exists():
        status("proxy", "Rodin: building the 3D proxy from front + back")
        r = gen.call(RODIN, {"input_image_urls": [url(front), url(back)],
                             "condition_mode": "concat", "geometry_file_format": "glb",
                             "material": "PBR", "quality": q["rodin"]})
        gen.download(r["model_mesh"]["url"], out / "proxy.glb")

    # 3. exact camera orbits of the proxy (+ guided painting)
    import face
    import guide

    guided = set(q["guide"]) if a.guide is None else set(filter(None, a.guide.split(",")))
    w, h = q["render"]
    for ps in passes:
        rdir, pvid, _ = files[ps]
        cams = rdir / "cameras.json"
        if not cams.exists() or json.loads(cams.read_text())["w"] != w:
            status("render", f"Blender: {ps} orbit at {w}x{h}")
            shutil.rmtree(rdir, ignore_errors=True)
            sh(BLENDER, "-b", "-P", Path(__file__).parent / "render_turntable.py", "--",
               out / "proxy.glb", rdir, *orbit_args(ps), stdout=subprocess.DEVNULL)
            pvid.unlink(missing_ok=True)
        src = rdir
        if ps in guided:  # paint consistent photos onto the proxy, render that orbit instead
            src = out / f"guided_render_{ps}"
            grid, keys = out / f"grid_{ps}.png", out / f"keys_{ps}" / "keyframes.json"
            if not grid.exists():
                status("render", f"Guide: one {len(guide.VIEWS)}-view grid edit for the {ps} pass")
                guide.make_grid(rdir, out / f"grid_{ps}_in.png")
                ref = front
                if ps in ("head", "combo"):
                    ref = out / "head_ref.png"
                    if not ref.exists():
                        face.head_reference(front, ref)
                im_g = gen.IMAGE_MODELS["gpt"]
                r = gen.call(im_g["edit"], {"prompt": guide.GRID_PROMPT,
                                            "image_urls": [url(out / f"grid_{ps}_in.png"), url(ref)],
                                            **im_g["edit_args"],
                                            "image_size": {"width": guide.CELL[0] * guide.COLS,
                                                           "height": guide.CELL[1] * guide.ROWS}})
                gen.download(r["images"][0]["url"], grid)
                shutil.rmtree(src, ignore_errors=True)
            if not keys.exists():
                guide.split_grid(grid, rdir, keys.parent)
                shutil.rmtree(src, ignore_errors=True)
            if not (src / "cameras.json").exists():
                status("render", f"Blender: painted {ps} orbit")
                sh(BLENDER, "-b", "-P", Path(__file__).parent / "render_turntable.py", "--",
                   out / "proxy.glb", src, *orbit_args(ps), "--paint", keys, stdout=subprocess.DEVNULL)
                pvid.unlink(missing_ok=True)
        if not pvid.exists():
            sh("ffmpeg", "-loglevel", "error", "-y", "-framerate", FPS, "-i", src / "%04d.png",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", pvid)

    # 4. photoreal recast of each orbit (same geometry and camera)
    for ps in passes:
        _, pvid, rvid = files[ps]
        if not rvid.exists():
            ref = front
            if ps in guided:  # the front keyframe matches what is painted on the proxy
                ref = out / f"keys_{ps}" / f"key_{guide.VIEWS[0]:04d}.png"
            elif ps == "head":  # a close-up reference gives the close-up pass the real face detail
                ref = out / "head_ref.png"
                if not ref.exists():
                    face.head_reference(front, ref)
            status("recast", f"H3 Recast {q['recast']}: {ps} orbit -> photoreal (a few minutes)")
            r = gen.call(RECAST, {"video_url": url(pvid),
                                  "reference_image_urls": [url(ref)], "prompt": GUIDED_PROMPT if ps in guided else RECAST_PROMPT[ps],
                                  "resolution": q["recast"], "enhance_realism": q["realism"]})
            gen.download(r["video"]["url"], rvid)
            (out / "v2v.json").write_text(json.dumps(
                {"model": RECAST, "label": f"MiniMax H3 Max Recast {q['recast']}"}))

    # 5. frames + exact cameras (+ depth targets) -> COLMAP sparse
    from proxy_cams import build_sparse, pick_frames

    drop = {}  # pass -> set of video frame indices
    for part in filter(None, a.drop.split(";")):
        ps, ranges = part.split(":")
        for r in ranges.split(","):
            lo, _, hi = r.partition("-")
            drop.setdefault(ps.strip(), set()).update(range(int(lo), int(hi or lo) + 1))
    picks, sparse_passes = [], []
    fdir = out / "frames"
    shutil.rmtree(fdir, ignore_errors=True)
    for ps in passes:
        rdir, _, rvid = files[ps]
        n_vid = n_frames(rvid)
        n_ren = len(json.loads((rdir / "cameras.json").read_text())["frames"])
        if n_vid != n_ren:
            print(f"note: {rvid.name} has {n_vid} frames (render has {n_ren}); mapping by time")
        n_pick = q["frames"] if ps == "combo" else min(q["frames"], ORBIT_FRAMES)
        vid_idx, ren_idx = pick_frames(n_pick, n_vid, n_ren)
        tmp = fdir / f"all_{ps}"
        tmp.mkdir(parents=True)
        sh("ffmpeg", "-loglevel", "error", "-i", rvid, tmp / "%05d.png")
        allf = sorted(tmp.glob("*.png"))
        bad = set(drop.get(ps, ()))
        if not a.no_face_check:
            status("upload", f"Face check: blinks / expression changes in the {ps} pass")
            found, _ = face.bad_frames(allf)
            print(f"face check {ps}: dropping video frames {sorted(found)}")
            bad |= found
        keep = ~np.isin(vid_idx, sorted(bad))
        vid_idx, ren_idx = vid_idx[keep], ren_idx[keep]
        for k, i in enumerate(vid_idx):
            shutil.copy(allf[i], fdir / f"{ps}_{k:04d}.png")
        shutil.rmtree(tmp)
        picks.append([rvid.name, ps, vid_idx.tolist(), None])
        sparse_passes.append({"prefix": ps, "cams": rdir / "cameras.json", "frames": fdir,
                              "render_idx": ren_idx})
    status("upload", "Exact cameras + mesh points (+ depth targets)")
    _, colour = build_sparse(out, sparse_passes, depth=q["depth"])
    for pk in picks:
        pk[3] = colour.get(pk[1])
    if passes == ["combo"]:  # the gaze follows the camera: only frontal views may train the eyes
        import eyes
        shutil.rmtree(out / "ignore", ignore_errors=True)
        eyes.make_masks(out)
        eyes.proxy_masks(out)

    if a.local_only:
        status("upload", "Local steps done (--local-only)", state="idle")
        return

    # 6-7. Modal: cut-outs in parallel, then train
    import modal
    import modal_splat as ms

    cur = "upload"
    try:
        with modal.enable_output(), ms.app.run():
            status("upload", "Uploading videos to Modal")
            with ms.vol.batch_upload(force=True) as b:
                for clip, *_ in picks:
                    b.put_file(out / clip, f"/{a.name}/{clip}")
            cur = "prep"
            status("prep", f"Modal: extracting frames + BiRefNet cut-outs ({sum(len(x[2]) for x in picks)} frames, parallel)")
            names = ms.extract.remote(a.name, picks)
            with ms.vol.batch_upload(force=True) as b:  # extract() cleared the old sparse model
                b.put_directory(out / "sparse", f"/{a.name}/scene/sparse")
                if (out / "proxy_mask").exists():
                    b.put_directory(out / "proxy_mask", f"/{a.name}/scene/proxy_mask")
                if (out / "ignore").exists():
                    b.put_directory(out / "ignore", f"/{a.name}/scene/ignore")
            chunks = [names[i:i + 12] for i in range(0, len(names), 12)]
            list(ms.cutout.map([a.name] * len(chunks), chunks))
            cur = "train"
            mcmc_note = f" · MCMC cap {q['mcmc']:,}" if q["mcmc"] else " · dense" if q["dense"] else ""
            status("train", f"Modal L40S: gsplat {q['steps']} steps on {len(names)} frames"
                            f"{' + depth loss' if q['depth'] else ''}"
                            f"{' + appearance' if q.get('app_opt') else ''}"
                            f"{mcmc_note} (~20-45 min)")
            if a.trainer == "v2":
                status("train", f"Modal L40S: v2 trainer on {len(names)} frames (~6 min)")
                metrics = ms.train2.remote(a.name)
                (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
                (out / "eval").mkdir(exist_ok=True)
                for e in ms.vol.listdir(f"/{a.name}/gsplat2/eval"):
                    with open(out / "eval" / Path(e.path).name, "wb") as f:
                        for chunk in ms.vol.read_file(e.path):
                            f.write(chunk)
            else:
                ms.train.remote(a.name, q["steps"], q["depth"], q.get("app_opt", False), q["mcmc"], q["antialiased"], q["dense"])
            ms.fetch_result(a.name)
    except BaseException as e:
        status(cur, f"Failed in {cur}: {str(e)[-400:]}", state="error")
        raise
    status("done", f"Splat ready ({a.quality})", state="done")
    print(f"\nDone: http://127.0.0.1:5199/?name={a.name}")


if __name__ == "__main__":
    main()
