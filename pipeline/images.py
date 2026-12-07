"""Front image generation: one full-body photo of a person, from any of several backends.

    gateway   Vercel AI Gateway (AI_GATEWAY_API_KEY). Any image model it lists, e.g. openai/gpt-image-2.6-flare,
              bfl/flux-2-pro, google/gemini-3-pro-image. https://ai-gateway.vercel.sh/v1/models
    fal       fal.ai (FAL_KEY). Any fal text-to-image endpoint that takes `prompt` and returns `images[0].url`.

The default is whichever key is set, gateway first. Or skip this entirely and bring your own photo (--front).
"""

import base64
import os
from pathlib import Path

import httpx

GATEWAY = "https://ai-gateway.vercel.sh/v1"
DEFAULT_MODEL = {"gateway": "openai/gpt-image-2.6-flare", "fal": "openai/gpt-image-2.6/flare/text-to-image"}
SIZE = (1088, 1920)  # portrait, full body. HumanOrbit rescales to 720p frames anyway

# What makes a good input for HumanOrbit: whole body in frame, feet visible, a neutral pose it can hold through
# the orbit, a plain backdrop it can cut out cleanly, and even light (it was trained on rendered scans).
STYLE = (
    "Full-body studio photograph, the person stands in a relaxed A-pose, arms slightly away "
    "from the body, feet visible, facing the camera. Calm neutral expression, mouth closed, eyes "
    "open and relaxed, looking straight into the lens. Plain seamless light-grey backdrop, soft "
    "even diffuse lighting, no hard shadows, sharp focus, photorealistic, 85mm lens."
)
A_POSE = "the person stands in a relaxed A-pose, arms slightly away from the body"


def prompt_for(person: str, pose: str | None = None) -> str:
    """`person` describes who; `pose` optionally replaces the A-pose (e.g. 'he stands with hands in his pockets')."""
    return f"{person}. {STYLE.replace(A_POSE, pose) if pose else STYLE}"


def default_backend() -> str:
    for backend, key in (("gateway", "AI_GATEWAY_API_KEY"), ("fal", "FAL_KEY")):
        if os.environ.get(key):
            return backend
    raise SystemExit("No image backend: set AI_GATEWAY_API_KEY or FAL_KEY in .env, or pass --front your_photo.png")


def generate(prompt: str, dest: Path, backend: str | None = None, model: str | None = None) -> str:
    """Generate one image into dest (PNG). Returns a short description of what was used."""
    backend = backend or default_backend()
    model = model or DEFAULT_MODEL[backend]
    print(f"[{backend}] {model}")
    data = (_gateway if backend == "gateway" else _fal)(prompt, model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  -> {dest}")
    return f"{backend}:{model}"


def _gateway(prompt: str, model: str) -> bytes:
    headers = {"Authorization": f"Bearer {os.environ['AI_GATEWAY_API_KEY']}"}
    with httpx.Client(base_url=GATEWAY, headers=headers, timeout=600) as c:
        kind = next((m.get("type") for m in c.get("/models").json()["data"] if m["id"] == model), None)
        if kind is None:
            raise SystemExit(f"{model} is not in the gateway's model list ({GATEWAY}/models)")
        if kind == "image":  # image-only models: OpenAI-compatible images endpoint
            body = {"model": model, "prompt": prompt, "n": 1, "size": f"{SIZE[0]}x{SIZE[1]}"}
            r = c.post("/images/generations", json=body)
            if r.status_code == 400 and "size" in r.text:  # not every model takes arbitrary sizes
                r = c.post("/images/generations", json={**body, "size": "1024x1536"})
            r.raise_for_status()
            item = r.json()["data"][0]
            return base64.b64decode(item["b64_json"]) if item.get("b64_json") else _download(item["url"])
        # multimodal LLMs (Gemini image models): chat completions, image comes back in message.images
        r = c.post("/chat/completions", json={
            "model": model, "modalities": ["text", "image"],
            "messages": [{"role": "user", "content": f"Generate a 9:16 portrait image. {prompt}"}]})
        r.raise_for_status()
        url = r.json()["choices"][0]["message"]["images"][0]["image_url"]["url"]
        return base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else _download(url)


def _fal(prompt: str, model: str) -> bytes:
    import fal_client

    args = {"prompt": prompt}
    if "gpt-image" in model:
        args |= {"image_size": {"width": SIZE[0], "height": SIZE[1]}, "quality": "high", "output_format": "png"}
    r = fal_client.subscribe(model, arguments=args)
    return _download(r["images"][0]["url"])


def _download(url: str) -> bytes:
    r = httpx.get(url, follow_redirects=True, timeout=300)
    r.raise_for_status()
    return r.content
