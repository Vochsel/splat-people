"""Cache the public Curls playback files for Vite. No API keys or GPU runs."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

DEMO = "curls-4d-v1"
BASE = f"https://pub-70227b4b6ec941678ce6c123dfa917a6.r2.dev/splats/{DEMO}"
FILES = {
    "motion.bin": "905255e5d12f1e75044cf413ef215e14d32210e452e0aa0a82feb1ec7212680a",
    "sh.bin": "860c0e4c05bfa46cadc3280a1d1476c2a9df334d5f1be4ee70969dc95404d2bf",
    "eyes.bin": "edd10b2ba01def913e311c32de9c52e15df7b98e9e9f26e98495640355f31656",
    "portrait.mp4": "c130d017060ed027fffd8868d498084350f29720569c84904ff9f93f29757b03",
    "scene.v2.json": "9e3f94c21a35228f2eeb2a4699cd77c8f16d422d5979bea09063fb65b107259e",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected content for {path}. Choose an empty demo directory.")


def fetch(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = dest / name
        if path.exists():
            verify(path, digest)
        else:
            with NamedTemporaryFile(dir=dest) as tmp:
                req = Request(f"{BASE}/{name}", headers={"User-Agent": "splat-people/1.0 (+https://github.com/Vochsel/splat-people)"})
                with urlopen(req, timeout=60) as response:
                    while chunk := response.read(1024 * 1024):
                        tmp.write(chunk)
                tmp.flush()
                verify(Path(tmp.name), digest)
                os.link(tmp.name, path)
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[2] / "out" / DEMO)
    fetch(parser.parse_args().dest)
