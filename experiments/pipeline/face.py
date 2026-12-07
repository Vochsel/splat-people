"""Face checks with MediaPipe FaceLandmarker (models/face_landmarker.task).

expressions(frames)  per-frame blendshape scores (blink, smile, jaw) or None when no face is seen
bad_frames(frames)   indices where the person blinks or the expression drifts from the usual one
head_reference(img)  head-and-shoulders crop of the front image, used as the head-pass reference
"""

from pathlib import Path

import numpy as np
from PIL import Image

MODEL = Path(__file__).parent.parent / "models" / "face_landmarker.task"
_landmarker = None


def _lm():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        _landmarker = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            output_face_blendshapes=True, output_facial_transformation_matrixes=True,
            num_faces=1))
    return _landmarker


def _detect(img: Image.Image):
    import mediapipe as mp
    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    return _lm().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))


def expressions(frames: list[Path]) -> list[dict | None]:
    out = []
    for f in frames:
        img = Image.open(f)
        img = img.resize((img.width // 2, img.height // 2))
        r = _detect(img)
        if not r.face_blendshapes:
            out.append(None)
            continue
        b = {c.category_name: c.score for c in r.face_blendshapes[0]}
        m = np.array(r.facial_transformation_matrixes[0])
        yaw = float(np.degrees(np.arctan2(m[0, 2], m[2, 2])))
        out.append({"yaw": yaw, "blink": (b["eyeBlinkLeft"] + b["eyeBlinkRight"]) / 2,
                    "smile": (b["mouthSmileLeft"] + b["mouthSmileRight"]) / 2,
                    "jaw": b["jawOpen"]})
    return out


def bad_frames(frames: list[Path], blink=0.45, drift=0.2, pad=1) -> tuple[set[int], list]:
    """Blinks (eyes closing) and expression drift (smile / jaw away from the median).
    pad: also drop neighbours, since a blink starts and ends between sampled frames."""
    ex = expressions(frames)
    # blendshapes are only trustworthy near frontal: eyes up to ~55 deg, mouth up to ~30 deg
    eyes = [e for e in ex if e and abs(e["yaw"]) < 55]
    mouth = [e for e in ex if e and abs(e["yaw"]) < 30]
    if len(mouth) < 3:
        return set(), ex
    med = {k: float(np.median([e[k] for e in mouth])) for k in ("blink", "smile", "jaw")}
    bad = set()
    for i, e in enumerate(ex):
        if not e:
            continue
        # absolute threshold: if the eyes droop for half the orbit, the median is no baseline
        closed = abs(e["yaw"]) < 55 and e["blink"] > blink
        moved = abs(e["yaw"]) < 30 and (abs(e["smile"] - med["smile"]) > drift
                                         or abs(e["jaw"] - med["jaw"]) > drift)
        if closed or moved:
            bad.update(range(i - pad, i + pad + 1))
    return {i for i in bad if 0 <= i < len(frames)}, ex


def head_reference(front: Path, out: Path, aspect=9 / 16) -> Path:
    """Crop the head and shoulders (same framing as the head orbit) and upscale for the reference."""
    img = Image.open(front).convert("RGB")
    # the detector wants a large face: search crops of the top of a full-body image
    for frac in (1.0, 0.45, 0.3, 0.2):
        s = int(img.width * frac) if frac < 1 else img.width
        for y in range(0, max(1, img.height // 2 - s // 2), max(1, s // 3)):
            for x in range(0, img.width - s + 1, max(1, s // 3)):
                sub = img.crop((x, y, x + s, y + s)) if frac < 1 else img
                r = _detect(sub)
                if r.face_landmarks:
                    pts = np.array([(x * (frac < 1) + p.x * sub.width, y * (frac < 1) + p.y * sub.height)
                                    for p in r.face_landmarks[0]])
                    break
            else:
                continue
            break
        else:
            continue
        break
    else:
        raise RuntimeError(f"no face found in {front}")
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    fh = y1 - y0
    h = fh * 3.2  # head orbit frame is ~0.25 of the body: face ~ 1/3 of the frame height
    cx, top = (x0 + x1) / 2, y0 - fh * 0.75
    w = h * aspect
    box = [cx - w / 2, top, cx + w / 2, top + h]
    crop = img.crop(tuple(int(round(v)) for v in box))
    crop.resize((1080, 1920), Image.LANCZOS).save(out)
    return out
