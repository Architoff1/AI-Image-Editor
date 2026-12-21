# engine.py: the edit itself. The photo and the sentence go to FLUX.2 klein 4B exactly as typed.
# There is no parser, no list of operations and no per-operation mask: the model was trained on
# image + instruction pairs and decides what to change. We only control what must be KEPT (protect.py)
# and we measure what changed (measure.py).
import os
import time

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

import settings
import protect
import measure

_editor = {}


def working_size(width, height, max_pixels=None, multiple=16):
    """Size the model works at: at most `max_pixels`, both sides a multiple of 16 (the model needs that).
    We resize ourselves so the model never crops the photo, so its output lines up with ours."""
    max_pixels = max_pixels or settings.MAX_PIXELS
    scale = min(1.0, (max_pixels / float(width * height)) ** 0.5)
    w = max(multiple, int(width * scale) // multiple * multiple)
    h = max(multiple, int(height * scale) // multiple * multiple)
    return w, h


def _dtype(name):
    import torch
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def load_editor(dtype_name=None):
    """Load FLUX.2 klein once. EDIT_LOAD decides the placement (see settings). dtype_name overrides EDIT_DTYPE."""
    if settings.EDIT_BACKEND in ("space", "modal"):
        return None
    name = dtype_name or (settings.EDIT_DTYPE if settings.EDIT_DTYPE != "auto" else "float16")
    if _editor.get("dtype") == name:
        return _editor["pipe"]
    if _editor:                      # switching format: free the old copy first
        unload_editor()
    import torch
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
    dtype = _dtype(name)
    mid, gpu = settings.EDIT_MODEL_ID, settings.EDIT_GPU
    if settings.EDIT_LOAD == "gpu_te4bit":
        from transformers import BitsAndBytesConfig, Qwen3ForCausalLM
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            mid, subfolder="text_encoder", device_map={"": gpu}, dtype=dtype,   # same format as the transformer
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=dtype))
        transformer = Flux2Transformer2DModel.from_pretrained(mid, subfolder="transformer", torch_dtype=dtype,
                                                              device_map={"": gpu})
        pipe = Flux2KleinPipeline.from_pretrained(mid, transformer=transformer, text_encoder=text_encoder,
                                                  torch_dtype=dtype)
        pipe.vae.to(f"cuda:{gpu}")
    else:
        pipe = Flux2KleinPipeline.from_pretrained(mid, torch_dtype=dtype)
        if settings.EDIT_LOAD == "offload":
            pipe.enable_model_cpu_offload(gpu_id=gpu)
        else:
            pipe.to(f"cuda:{gpu}")
    _editor.update(pipe=pipe, dtype=name)
    return pipe


def unload_editor():
    import gc
    _editor.clear()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def choose_dtype(test_image, instruction="make the sky golden", seed=0):
    """EDIT_DTYPE "auto": try float16 (fast on a T4); if the picture comes out blank or broken, use bfloat16.
    Returns (chosen name, seconds for the test edit, notes)."""
    notes = []
    order = ["float16", "bfloat16"] if settings.EDIT_DTYPE == "auto" else [settings.EDIT_DTYPE]
    for name in order:
        load_editor(name)
        t = time.time()
        out = generate(test_image, instruction, seed)
        sec = round(time.time() - t, 1)
        bad = looks_broken(out) or _has_nan_look(out)
        notes.append(f"{name}: {sec} s, {'broken' if bad else 'ok'}")
        if not bad:
            return name, sec, notes
    raise EditError("The model gave broken pictures in every number format: " + "; ".join(notes))


def _has_nan_look(image):
    """float16 overflow often gives a single flat colour or pure black; looks_broken covers flat pictures."""
    a = np.asarray(image.convert("L"), dtype=np.float32)
    return a.mean() < 3 or a.mean() > 252


def looks_broken(image):
    """True if the model returned an almost flat image (black/grey): a sign of a number-format problem."""
    return float(np.asarray(image.convert("L"), dtype=np.float32).std()) < 2.0


def space_size(width, height, max_side=None, multiple=16):
    """Size for the Space: each side 256..max_side, a multiple of 16, aspect ratio kept."""
    max_side = max_side or settings.SPACE_MAX_SIDE
    scale = min(1.0, max_side / max(width, height))
    w = max(256, int(width * scale) // multiple * multiple)
    h = max(256, int(height * scale) // multiple * multiple)
    return min(w, max_side), min(h, max_side)


_space = {}


def generate_space(image, instruction, seed, steps=None, guidance=None):
    """One raw edit done by the Hugging Face Space. Only the resized photo and the sentence are sent."""
    import tempfile
    from gradio_client import Client, handle_file
    if "client" not in _space:
        _space["client"] = Client(settings.EDIT_SPACE, token=os.environ.get("HF_TOKEN") or None, verbose=False)
    W, H = space_size(*image.size)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "in.png")
        image.resize((W, H), Image.LANCZOS).save(path)
        try:
            result, _ = _space["client"].predict(
                prompt=instruction, input_images=[{"image": handle_file(path), "caption": None}],
                mode_choice="Distilled (4 steps)", seed=int(seed), randomize_seed=False, width=W, height=H,
                num_inference_steps=steps or settings.EDIT_STEPS,
                guidance_scale=settings.EDIT_GUIDANCE if guidance is None else guidance,
                prompt_upsampling=False, api_name="/infer")
        except Exception as e:
            text = str(e)
            if "quota" in text.lower():
                raise EditError("The free GPU allowance on Hugging Face is used up for now. "
                                "Sign in with an HF token (HF_TOKEN) for more, or try again later.") from e
            raise EditError(f"The editing server did not answer: {text[:200]}") from e
        out_path = result["path"] if isinstance(result, dict) else result
        out = Image.open(out_path).convert("RGB")
        out.load()
    return out.resize(image.size, Image.LANCZOS)


_modal = {}


def generate_modal(image, instruction, seed, steps=None, guidance=None):
    """One raw edit on our own Modal GPU (modal_app.py, deployed with `modal deploy`)."""
    import io
    import modal
    if "editor" not in _modal:
        try:
            _modal["editor"] = modal.Cls.from_name(settings.MODAL_APP, "Editor")()
        except Exception as e:
            raise EditError("The Modal editing server is not set up. Run `modal token new`, then "
                            "`modal deploy modal_app.py`.") from e
    W, H = working_size(*image.size)
    buf = io.BytesIO()
    image.resize((W, H), Image.LANCZOS).save(buf, format="PNG")
    try:
        r = _modal["editor"].edit.remote(buf.getvalue(), instruction, int(seed), steps or settings.EDIT_STEPS,
                                         settings.EDIT_GUIDANCE if guidance is None else guidance)
    except Exception as e:
        raise EditError(f"The Modal editing server failed: {str(e)[:200]}") from e
    out = Image.open(io.BytesIO(r["png"])).convert("RGB")
    return out.resize(image.size, Image.LANCZOS)


def generate(image, instruction, seed, steps=None, guidance=None):
    """One raw edit at the original size (the model works at <=1 MP; we scale back up)."""
    image = image.convert("RGB")
    if settings.EDIT_BACKEND == "space":
        return generate_space(image, instruction, seed, steps, guidance)
    if settings.EDIT_BACKEND == "modal":
        return generate_modal(image, instruction, seed, steps, guidance)
    import torch
    pipe = load_editor(_editor.get("dtype"))
    W, H = working_size(*image.size)
    small = image.resize((W, H), Image.LANCZOS)
    out = pipe(image=small, prompt=instruction, height=H, width=W,
               num_inference_steps=steps or settings.EDIT_STEPS,
               guidance_scale=settings.EDIT_GUIDANCE if guidance is None else guidance,
               generator=torch.Generator(device="cpu").manual_seed(int(seed))).images[0]
    return out.resize(image.size, Image.LANCZOS)


class EditError(ValueError):
    """An edit failure with a message a user can act on."""


def needs_retry(info):
    """A version is retried when the model returned a blank picture or the protected area's edge shows."""
    if info.get("broken_output"):
        return "blank output"
    if info.get("seam_diff") is not None and info["seam_diff"] > settings.SEAM_LIMIT:
        return "visible edge around the kept area"
    return None


def _torch_gpu():
    """torch if a local GPU is in use, else None (the Space backend needs no torch on this machine)."""
    if settings.EDIT_BACKEND in ("space", "modal"):
        return None
    import torch
    return torch if torch.cuda.is_available() else None


def face_change(kept, raw, mask):
    """How much the model changed the kept faces themselves, after allowing for lighting and position:
    % of the inner face where kept (aligned, relit) and model differ strongly. High when the edit is about the
    face (glasses, expression) or the model re-drew the face; then the user may prefer the model's version."""
    inner = ~protect.grow(~mask, 8)
    if not inner.any():
        inner = mask
    d = np.abs(np.asarray(kept, dtype=np.int16) - np.asarray(raw.convert("RGB"), dtype=np.int16)).max(axis=2)
    return round(100.0 * float((d[inner] > settings.FACE_CHANGE_PIXEL).mean()), 1)


def one_version(image, instruction, seed, protect_mask, light_mask=None, exact_mask=None):
    """light_mask: kept areas that may take on the edit's lighting (the 'keep unchanged' things).
    exact_mask: pixels that must come back exactly as they were (outside a marked edit area)."""
    torch = _torch_gpu()
    if torch:
        try:
            torch.cuda.reset_peak_memory_stats(settings.EDIT_GPU)
        except RuntimeError:      # GPU not started yet in this process: memory numbers are skipped
            torch = None
    t0 = time.time()
    try:
        raw = generate(image, instruction, seed)
    except Exception as e:
        if torch and isinstance(e, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
            raise EditError("The GPU ran out of memory. Try a smaller photo, or restart the session.")
        raise
    seconds = round(time.time() - t0, 1)
    source, light = image, {}
    if settings.ALIGN_FACES and light_mask is not None and light_mask.any():
        source, light_mask, light = protect.align_to_edit(image, raw, light_mask)
        protect_mask = light_mask | exact_mask if exact_mask is not None else light_mask
    if settings.MATCH_LIGHT and light_mask is not None and light_mask.any():
        source, more = protect.match_light(source, raw, light_mask)
        light.update(more)
        if exact_mask is not None and exact_mask.any():
            s_arr = np.asarray(source).copy()
            s_arr[exact_mask] = np.asarray(image)[exact_mask]
            source = Image.fromarray(s_arr)
    elif exact_mask is not None and exact_mask.any() and source is not image:
        s_arr = np.asarray(source).copy()
        s_arr[exact_mask] = np.asarray(image)[exact_mask]
        source = Image.fromarray(s_arr)
    if light_mask is not None and light_mask.any():
        info_face = {"face_change": face_change(source, raw, light_mask)}
    else:
        info_face = {}
    final = protect.paste_protected(source, raw, protect_mask)
    if exact_mask is not None and exact_mask.any():        # outside a marked area: exactly the original
        f = np.asarray(final).copy()
        f[exact_mask] = np.asarray(image)[exact_mask]
        final = Image.fromarray(f)
    info = measure.summarise(image, raw, final, protect_mask)
    info.update(light)
    info.update(info_face)
    info.update(seed=int(seed), seconds=seconds, broken_output=looks_broken(raw))
    if torch:
        info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated(settings.EDIT_GPU) / 1e9, 2)
    return {"seed": int(seed), "raw": raw, "final": final, "info": info, "mask": protect_mask}


def run_edit(image, instruction, protect_text=None, seeds=(0,), protect_mask=None, edit_area=None,
             auto_retry=None):
    """The whole v2 pipeline for one photo.
    1. find what to keep: the words in protect_text (SAM 3), plus everything outside edit_area if one is given,
    2. edit once per seed, 3. copy kept pixels back, 4. measure what changed,
    5. if a version is blank or its kept area's edge shows, try the next seed (at most MAX_RETRIES times).
    Returns (list of versions, protect_mask, found)."""
    image = image.convert("RGB")
    if not (instruction or "").strip():
        raise EditError("Type what should change.")
    auto_retry = settings.AUTO_RETRY if auto_retry is None else auto_retry
    protect_text = settings.PROTECT_DEFAULT if protect_text is None else protect_text
    found = {}
    if protect_mask is None:
        protect_mask, found = protect.protected_mask(image, protect_text)
    light_mask, exact_mask = protect_mask.copy(), None
    if edit_area is not None:
        edit_area = np.asarray(edit_area, dtype=bool)
        if edit_area.shape != protect_mask.shape:
            raise EditError("The marked area does not match the photo size.")
        if not edit_area.any():
            raise EditError("The marked area is empty.")
        exact_mask = ~edit_area
        protect_mask = protect_mask | exact_mask          # outside the marked area is kept exactly
    if protect_mask.all():
        raise EditError("Everything is marked to be kept, so nothing can change. Clear 'Keep unchanged' "
                        "or mark a bigger area.")
    versions = []
    next_seed = max(seeds) + 1 if len(seeds) else 0
    for seed in seeds:
        v = one_version(image, instruction, seed, protect_mask, light_mask, exact_mask)
        tries = [{"seed": v["seed"], "reason": needs_retry(v["info"])}]
        while auto_retry and tries[-1]["reason"] and len(tries) <= settings.MAX_RETRIES:
            v = one_version(image, instruction, next_seed, protect_mask, light_mask, exact_mask)
            next_seed += 1
            tries.append({"seed": v["seed"], "reason": needs_retry(v["info"])})
        v["info"]["tries"] = tries
        v["info"]["problem"] = tries[-1]["reason"]
        versions.append(v)
    return versions, protect_mask, found


def open_photo(source):
    """Open an uploaded photo the right way up (phones store rotation in EXIF) and as RGB."""
    image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    if image.width * image.height > settings.MAX_UPLOAD_PIXELS:
        raise EditError(f"The photo is too big ({image.width}x{image.height}). "
                        f"Use one under {settings.MAX_UPLOAD_PIXELS // 1_000_000} megapixels.")
    return image.convert("RGB")


def png_bytes(image, record=None):
    """PNG in memory, tagged as AI-edited (and with what produced it, for traceability)."""
    import io
    import json
    meta = PngImagePlugin.PngInfo()
    meta.add_text("ai_edited", "true")
    meta.add_text("editor_version", settings.VERSION)
    if record:
        meta.add_text("edit_record", json.dumps(record))
    buf = io.BytesIO()
    image.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()
