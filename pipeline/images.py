"""Front image generation: one full-body photo of a person, from any of several backends.

    gateway   Vercel AI Gateway (AI_GATEWAY_API_KEY). Any image model it lists, e.g. openai/gpt-image-2.6-flare,
              bfl/flux-2-pro, google/gemini-3-pro-image. https://ai-gateway.vercel.sh/v1/models
    fal       fal.ai (FAL_KEY). Any fal text-to-image endpoint that takes `prompt` and returns `images[0].url`.

The default is whichever key is set, gateway first. Or skip this entirely and bring your own photo (--front).

With a reference photo (any photo of the person, a headshot is fine) an edit model draws them full body instead:
fal's GPT Image edit, or on the gateway a Gemini image model, which takes images in chat.
"""

import base64
import os
from pathlib import Path

import httpx

GATEWAY = "https://ai-gateway.vercel.sh/v1"
DEFAULT_MODEL = {"gateway": "openai/gpt-image-2.6-flare", "fal": "openai/gpt-image-2.6/flare/text-to-image"}
# Relaxed filter (text-to-image only, never with a reference photo of a real person): BFL Flux on the gateway takes
# providerOptions.blackForestLabs.safetyTolerance, 0 strictest .. 6 loosest; this account is approved up to 5.
# Other gateway models answer 200 but ignore safety options, so the relaxed path always uses Flux.
RELAXED_MODEL = "bfl/flux-2-pro"
RELAXED_TOLERANCE = 5
REF_MODEL = {"gateway": "google/gemini-3-pro-image", "fal": "openai/gpt-image-2.6/flare/edit"}
REF_PROMPT = ("The same person as in the reference photo, exactly: same face, eyes, nose, smile lines, hair, beard, "
              "skin tone and build. Keep their identity; only the framing, pose, clothes and setting change")
SIZES = {"body": ((1088, 1920), "9:16"), "head": ((1088, 1360), "4:5"), "object": ((1360, 1360), "1:1")}  # HumanOrbit rescales to 720p anyway

# What makes a good input for HumanOrbit: whole body in frame, feet visible, a neutral pose it can hold through
# the orbit, a plain backdrop it can cut out cleanly, and even light (it was trained on rendered scans).
STYLE = (
    "Full-body studio photograph, the person stands in a relaxed A-pose, arms slightly away "
    "from the body, feet visible, facing the camera. Calm neutral expression, mouth closed, eyes "
    "open and relaxed, looking straight into the lens. Plain seamless light-grey backdrop, soft "
    "even diffuse lighting, no hard shadows, sharp focus, photorealistic, 85mm lens."
)
A_POSE = "the person stands in a relaxed A-pose, arms slightly away from the body"
# an object: product-shot framing, whole thing in view, nothing touching the edges
OBJECT_STYLE = (
    "Studio product photograph of the whole object, centred, with space around it, slightly above eye level. "
    "Plain seamless light-grey backdrop, soft even diffuse lighting, no hard shadows, sharp focus, photorealistic."
)
# head and shoulders only: one orbit of the face, no full body (faster, and the face gets the whole frame)
HEAD_STYLE = (
    "Head-and-shoulders studio portrait, framed from the top of the chest up with a little space above the head, "
    "facing the camera. Calm neutral expression, mouth closed, eyes open and relaxed, looking straight into the "
    "lens. Plain seamless light-grey backdrop, soft even diffuse lighting, no hard shadows, sharp focus, "
    "photorealistic, 85mm lens."
)


def prompt_for(person: str, pose: str | None = None, framing: str = "body") -> str:
    """`person` describes who; `pose` optionally replaces the A-pose (e.g. 'he stands with hands in his pockets').
    framing="head": a head-and-shoulders portrait instead of the full body."""
    if framing == "head":
        return f"{person}. {HEAD_STYLE}"
    if framing == "object":
        return f"{person}. {OBJECT_STYLE}"
    return f"{person}. {STYLE.replace(A_POSE, pose) if pose else STYLE}"


def default_backend() -> str:
    for backend, key in (("gateway", "AI_GATEWAY_API_KEY"), ("fal", "FAL_KEY")):
        if os.environ.get(key):
            return backend
    raise SystemExit("No image backend: set AI_GATEWAY_API_KEY or FAL_KEY in .env, or pass --front your_photo.png")


def generate(prompt: str, dest: Path, backend: str | None = None, model: str | None = None,
             ref: Path | None = None, framing: str = "body", relaxed: bool = False) -> str:
    """Generate one image into dest (PNG). With `ref`, an edit model draws the person in that photo.
    relaxed: the provider's loosest approved content filter (text-to-image only). Returns what was used."""
    if relaxed:
        if ref:
            raise ValueError("the relaxed filter is for text-to-image only, not for photos of real people")
        model = model or RELAXED_MODEL
        if not model.startswith("bfl/"):
            raise ValueError("the relaxed filter needs a BFL Flux model (others ignore it)")
        print(f"[gateway] {model}  (safety tolerance {RELAXED_TOLERANCE})")
        data = _gateway(prompt, model, framing, {"providerOptions": {"blackForestLabs": {
            "safetyTolerance": RELAXED_TOLERANCE}}})
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return f"gateway:{model}:relaxed"
    if ref and not backend and os.environ.get("FAL_KEY"):
        # fal's GPT Image edit holds a likeness best: prefer it when both keys are set, but fall back to the
        # gateway if fal refuses (out of credit, bad key)
        try:
            return generate(prompt, dest, "fal", model, ref, framing)
        except Exception as e:
            if not os.environ.get("AI_GATEWAY_API_KEY"):
                raise
            print(f"  fal failed ({str(e)[:120]}), trying the gateway")
            backend, model = "gateway", None
    backend = backend or default_backend()
    model = model or (REF_MODEL if ref else DEFAULT_MODEL)[backend]
    print(f"[{backend}] {model}" + (f"  (reference: {ref})" if ref else ""))
    if ref:
        prompt = f"{REF_PROMPT}. {prompt}"
        data = _gateway_ref(prompt, model, ref, framing) if backend == "gateway" else _fal(prompt, model, ref, framing)
    else:
        data = _gateway(prompt, model, framing) if backend == "gateway" else _fal(prompt, model, None, framing)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  -> {dest}")
    return f"{backend}:{model}"


def _gateway(prompt: str, model: str, framing: str = "body", extra: dict | None = None) -> bytes:
    (w, h), aspect = SIZES[framing]
    headers = {"Authorization": f"Bearer {os.environ['AI_GATEWAY_API_KEY']}"}
    with httpx.Client(base_url=GATEWAY, headers=headers, timeout=600) as c:
        kind = next((m.get("type") for m in c.get("/models").json()["data"] if m["id"] == model), None)
        if kind is None:
            raise SystemExit(f"{model} is not in the gateway's model list ({GATEWAY}/models)")
        if kind == "image":  # image-only models: OpenAI-compatible images endpoint
            body = {"model": model, "prompt": prompt, "n": 1, "size": f"{w}x{h}", **(extra or {})}
            r = c.post("/images/generations", json=body)
            if r.status_code == 400 and "size" in r.text:  # not every model takes arbitrary sizes
                r = c.post("/images/generations", json={**body, "size": "1024x1536"})
            r.raise_for_status()
            item = r.json()["data"][0]
            return base64.b64decode(item["b64_json"]) if item.get("b64_json") else _download(item["url"])
        # multimodal LLMs (Gemini image models): chat completions, image comes back in message.images
        r = c.post("/chat/completions", json={
            "model": model, "modalities": ["text", "image"],
            "messages": [{"role": "user", "content": f"Generate a {aspect} portrait image. {prompt}"}]})
        r.raise_for_status()
        url = r.json()["choices"][0]["message"]["images"][0]["image_url"]["url"]
        return base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else _download(url)


def _gateway_ref(prompt: str, model: str, ref: Path, framing: str = "body") -> bytes:
    aspect = SIZES[framing][1]
    headers = {"Authorization": f"Bearer {os.environ['AI_GATEWAY_API_KEY']}"}
    mime = "image/png" if ref.suffix.lower() == ".png" else "image/jpeg"
    image = f"data:{mime};base64,{base64.b64encode(ref.read_bytes()).decode()}"
    with httpx.Client(base_url=GATEWAY, headers=headers, timeout=600) as c:
        r = c.post("/chat/completions", json={"model": model, "modalities": ["text", "image"], "messages": [{
            "role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                        {"type": "text", "text": f"Generate a {aspect} portrait image. {prompt}"}]}]})
        r.raise_for_status()
        url = r.json()["choices"][0]["message"]["images"][0]["image_url"]["url"]
        return base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else _download(url)


def _fal(prompt: str, model: str, ref: Path | None = None, framing: str = "body") -> bytes:
    w, h = SIZES[framing][0]
    import fal_client

    args = {"prompt": prompt}
    if ref:
        args["image_urls"] = [fal_client.upload_file(str(ref))]
    if "gpt-image" in model:
        args |= {"image_size": {"width": w, "height": h}, "quality": "high", "output_format": "png"}
    r = fal_client.subscribe(model, arguments=args)
    return _download(r["images"][0]["url"])


def _download(url: str) -> bytes:
    r = httpx.get(url, follow_redirects=True, timeout=300)
    r.raise_for_status()
    return r.content
