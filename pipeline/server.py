"""A local web page for the whole flow: a photo (upload or webcam) or a prompt in, a splat out, with live progress.

    uv run pipeline/server.py                # http://localhost:8765
    uv run pipeline/server.py --no-deploy    # the Modal apps are already deployed with this code

1. Pick a source: a webcam shot or headshot (an edit model draws the person full body), a full-body photo as is,
   or just a prompt. The front image is made locally (a few cents) and shown for you to check.
2. Start: the same job as make.py, on Modal. This server syncs its progress every few seconds (the same files
   sync.py pulls), and the page shows each step, the orbit video once it exists, and the splat when it's done.

Runs live in out/<name>/ like any other, so make.py and sync.py work on them too. The Modal job runs without this
server: stop it whenever, start it again later and it picks the run back up.
"""
import argparse
import base64
import json
import mimetypes
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).parent.parent
OUT = ROOT / "out"
WEB = Path(__file__).parent / "web"
SPLATS = ROOT / "viewer/public/splats"
VENDOR = ROOT / "viewer/node_modules"  # three + Spark, from the viewer's pnpm install
sys.path.insert(0, str(Path(__file__).parent))
import make  # noqa: E402  (loads .env)
import images  # noqa: E402

# text-to-image models the page offers (gateway ids)
T2I_MODELS = ("openai/gpt-image-2.6-flare", "bfl/flux-2-pro", "bfl/flux-2-max", "spacexai/grok-imagine-image-2.0",
              "spacexai/grok-imagine-image")

STEPS = ["front", "review", "orbit", "train", "merge", "done"]
SYNC_EVERY = 10  # seconds between pulls from the Modal volume, per live run
deploy_lock = threading.Lock()
deployed = False


def status(name: str) -> dict | None:
    try:
        return json.loads((OUT / name / "status.json").read_text())
    except Exception:
        return None


def set_status(name: str, step: str, message: str, state: str = "live"):
    (OUT / name / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))
    note_step(name)


def note_step(name: str):
    """Keep out/<name>/timeline.json: when each step was first seen, so the page can show how long each took."""
    st = status(name)
    if not st:
        return
    path = OUT / name / "timeline.json"
    tl = json.loads(path.read_text()) if path.exists() else {}
    if st["step"] not in tl:
        tl[st["step"]] = time.time()
        path.write_text(json.dumps(tl))


def unique_name(raw: str) -> str:
    base = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")[:32] or "person"
    name, i = base, 2
    while (OUT / name).exists():
        name, i = f"{base}-{i}", i + 1
    return name


def run_info(d: Path) -> dict:
    files = {f.name: f.stat().st_mtime for f in d.iterdir() if f.is_file() and not f.name.startswith(".")}
    tl = json.loads((d / "timeline.json").read_text()) if (d / "timeline.json").exists() else {}
    try:
        req = json.loads((d / "request.json").read_text())
    except Exception:
        req = {}
    return {"name": d.name, "status": status(d.name), "files": files, "timeline": tl, "framing": req.get("framing"),
            "splat": (SPLATS / f"{d.name}.ply").exists() and (SPLATS / f"{d.name}.json").exists(),
            "updated": max(files.values(), default=0)}


# --- background work --------------------------------------------------------------------------------------------

def make_front_job(name: str, source: str, prompt: str, image: Path | None, framing: str = "body",
                   relaxed: bool = False, model: str | None = None):
    try:
        if source == "full":
            set_status(name, "front", "Using your photo as the front image")
            make.make_front(name, front=image)
        else:
            what = ("Generating the front image" if source == "prompt" else
                    "Redrawing your photo as a studio portrait" if framing == "head" else
                    "Redrawing your photo as a studio product shot" if framing == "object" else
                    "Drawing them full body from your photo")
            set_status(name, "front", f"{what} (about a minute)")
            make.make_front(name, prompt=prompt or None, ref=image if source == "ref" else None, framing=framing,
                            relaxed=relaxed and source == "prompt",
                            **({"backend": "gateway", "model": model} if model and source == "prompt" else {}))
        set_status(name, "review", "Check the front image, then start the splat", state="review")
    except Exception as e:
        traceback.print_exc()
        set_status(name, "front", f"Front image failed: {str(e)[-300:]}", state="error")


def start_job(name: str, single: bool, skip_deploy: bool, orbit_model: str = "humanorbit", subject: str = "person"):
    global deployed
    try:
        if not skip_deploy:
            with deploy_lock:
                if not deployed:
                    set_status(name, "orbit", "Deploying the Modal apps (once per server start)")
                    make.deploy()
                    deployed = True
        set_status(name, "orbit", "Uploading to Modal")
        make.start(name, single=single, orbit_model=orbit_model, subject=subject)
        note_step(name)
    except Exception as e:
        traceback.print_exc()
        set_status(name, "orbit", f"Could not start on Modal: {str(e)[-300:]}", state="error")


def watcher():
    """Pull status, the orbit video and the finished splats of runs started here (they have a timeline.json) that
    are on Modal and not finished yet. Older runs are left to sync.py."""
    import sync
    while True:
        for d in sorted(OUT.glob("*/run.json")):
            name = d.parent.name
            st = status(name)
            if not (d.parent / "timeline.json").exists() or (d.parent / "metrics.json").exists() \
                    or (st and st["state"] in ("error", "review")):
                continue
            try:
                sync.sync(name)
                note_step(name)
            except Exception as e:
                print(f"sync {name}: {e}")
        time.sleep(SYNC_EVERY)


def delete_run(name: str) -> dict:
    """Remove a run everywhere: out/<name>/, its splats (and the full-body / head-orbit splats it was merged from,
    rig files included) in viewer/public/splats, and its folders on the Modal volume. A job still running on Modal
    is not stopped and may write some files back."""
    import shutil
    import modal_splat as ms
    out = OUT / name
    names = {name}
    try:
        spec = json.loads((out / "run.json").read_text()).get("spec")
        if spec:
            names |= {spec["base"], *(t["name"] for t in spec["tiles"])}
    except Exception:
        pass
    gone = []
    for n in names:
        for f in SPLATS.glob(f"{n}.*"):
            f.unlink(); gone.append(f"splats/{f.name}")
    if out.is_dir():
        shutil.rmtree(out); gone.append(f"out/{name}/")
    for n in names:
        for path in (f"/{n}", f"/_humanorbit/{n}", f"/_humanorbit_in/{n}.png"):
            try:
                ms.vol.remove_file(path, recursive=True); gone.append(f"modal:{path}")
            except Exception:
                pass  # not there
    print(f"deleted {name}: {', '.join(gone)}")
    return {"name": name, "deleted": gone}


# --- http -------------------------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    skip_deploy = False

    def log_message(self, fmt, *args):
        if not self.path.startswith("/api/runs") or self.command != "GET":
            sys.stderr.write(f"{self.command} {self.path}\n")

    def send(self, code: int, body: bytes | str | dict, ctype: str = "application/json"):
        if isinstance(body, dict) or isinstance(body, list):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def file(self, path: Path, root: Path):
        path, root = path.resolve(), root.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return self.send(404, {"error": "not found"})
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            ctype = "text/javascript"
        rng = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        start, end = (int(rng[1]), int(rng[2]) if rng[2] else size - 1) if rng else (0, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_GET(self):
        p = unquote(urlparse(self.path).path)
        if p == "/":
            return self.file(WEB / "index.html", WEB)
        if p == "/api/runs":
            runs = [run_info(d) for d in OUT.iterdir() if d.is_dir() and not d.name.startswith("_")] \
                if OUT.exists() else []
            return self.send(200, sorted(runs, key=lambda r: -r["updated"]))
        for prefix, root in (("/out/", OUT), ("/splats/", SPLATS), ("/vendor/", VENDOR), ("/web/", WEB)):
            if p.startswith(prefix):
                return self.file(root / p[len(prefix):], root)
        self.send(404, {"error": "not found"})

    def do_POST(self):
        p = urlparse(self.path).path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception:
            return self.send(400, {"error": "bad json"})
        if p == "/api/runs":
            source = body.get("source")  # ref | full | prompt
            framing = body.get("framing") if body.get("framing") in ("head", "object") else "body"
            subject = (body.get("subject") or "").strip()[:60] or ("object" if framing == "object" else "person")
            prompt = (body.get("prompt") or "").strip()
            relaxed = bool(body.get("relaxed")) and source == "prompt"  # text-to-image only, never a real photo
            model = body.get("model") if source == "prompt" and body.get("model") in T2I_MODELS else None
            if relaxed and not (model or "").startswith("bfl/"):
                model = images.RELAXED_MODEL
            if source not in ("ref", "full", "prompt"):
                return self.send(400, {"error": "source must be ref, full or prompt"})
            if source == "prompt" and not prompt:
                return self.send(400, {"error": "describe the person"})
            if source != "prompt" and not body.get("image"):
                return self.send(400, {"error": "no image"})
            name = unique_name(body.get("name") or "person")
            out = OUT / name
            out.mkdir(parents=True)
            image = None
            if source != "prompt":
                head, data = body["image"].split(",", 1)
                image = out / ("upload.png" if "png" in head else "upload.jpg")
                image.write_bytes(base64.b64decode(data))
            (out / "request.json").write_text(json.dumps({"source": source, "prompt": prompt, "framing": framing, "subject": subject,
                                                          "image": image.name if image else None,
                                                          "relaxed": relaxed, "model": model}))
            set_status(name, "front", "Queued")
            threading.Thread(target=make_front_job, args=(name, source, prompt, image, framing, relaxed, model), daemon=True).start()
            return self.send(200, {"name": name})
        m = re.fullmatch(r"/api/runs/([\w-]+)/front", p)
        if m:  # make the front image again, from the same request
            out = OUT / m[1]
            try:
                req = json.loads((out / "request.json").read_text())
            except Exception:
                return self.send(400, {"error": "this run wasn't started here"})
            set_status(m[1], "front", "Queued")
            image = out / req["image"] if req["image"] else None
            threading.Thread(target=make_front_job, args=(m[1], req["source"], req["prompt"], image,
                                                          req.get("framing", "body"),
                                                          bool(req.get("relaxed")) and req["source"] == "prompt",
                                                          req.get("model")),
                             daemon=True).start()
            return self.send(200, {"name": m[1]})
        m = re.fullmatch(r"/api/runs/([\w-]+)/delete", p)
        if m:
            if not (OUT / m[1]).is_dir():
                return self.send(404, {"error": "no such run"})
            return self.send(200, delete_run(m[1]))
        m = re.fullmatch(r"/api/runs/([\w-]+)/start", p)
        if m:
            name = m[1]
            st = status(name)
            if not (OUT / name / "front.png").exists():
                return self.send(400, {"error": "no front image yet"})
            if st and st["state"] == "live" and st["step"] in ("orbit", "train", "merge"):
                return self.send(409, {"error": "already running"})
            for f in ("timeline.json",):  # a restart times from here
                tl = OUT / name / f
                if tl.exists():
                    t = json.loads(tl.read_text())
                    tl.write_text(json.dumps({k: v for k, v in t.items() if k in ("front", "review")}))
            try:  # a headshot or an object is a single orbit: there is no full body to merge it into
                req = json.loads((OUT / name / "request.json").read_text())
            except Exception:
                req = {}
            one = req.get("framing") in ("head", "object") or bool(body.get("single"))
            model = body.get("orbit_model") if body.get("orbit_model") in ("humanorbit", "wan22-orbit", "wan22-rotate") \
                else "humanorbit"
            threading.Thread(target=start_job, args=(name, one, self.skip_deploy, model, req.get("subject", "person")),
                             daemon=True).start()
            return self.send(200, {"name": name})
        self.send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-deploy", action="store_true", help="the Modal apps are already deployed with this code")
    a = ap.parse_args()
    if not (VENDOR / "three").exists():
        print("note: run `cd viewer && pnpm install` for the 3D view (three + Spark come from there)")
    OUT.mkdir(exist_ok=True)
    Handler.skip_deploy = a.no_deploy
    threading.Thread(target=watcher, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"splat-people on http://localhost:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
