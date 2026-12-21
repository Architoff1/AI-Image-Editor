"""Checks and fetches the two model files the editor needs into models/.

    python tools/fetch_models.py           fetch whatever is missing (resumes a broken download)
    python tools/fetch_models.py --check   only report; exit code 1 if something is missing

FLUX.2 klein 4B (Apache-2.0, not gated): about 16 GB. Face detector YuNet (MIT): 230 KB.
"""
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
FLUX_ID = "black-forest-labs/FLUX.2-klein-4B"
FLUX_DIR = os.path.join(MODELS, "FLUX.2-klein-4B")
# The repo also holds a 7.75 GB single-file copy for other tools and sample pictures; the editor needs neither.
FLUX_SKIP = ["flux-2-klein-4b.safetensors", "*.jpg"]
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET = os.path.join(MODELS, "face_detection_yunet.onnx")


def flux_problems():
    """List of what is missing or incomplete in the local FLUX.2 klein folder (empty list = ready)."""
    index = os.path.join(FLUX_DIR, "model_index.json")
    if not os.path.exists(index):
        return ["model not downloaded"]
    problems = []
    # components are the entries shaped like ["library", "ClassName"]; others are plain settings
    parts = [k for k, v in json.load(open(index)).items()
             if not k.startswith("_") and isinstance(v, list) and len(v) == 2]
    for part in parts:
        folder = os.path.join(FLUX_DIR, part)
        if not os.path.isdir(folder):
            problems.append(f"{part}/ missing")
            continue
        files = os.listdir(folder)
        shard_index = [f for f in files if f.endswith(".safetensors.index.json")]
        if shard_index:   # weights split into shards: every shard named in the index must be there
            needed = set(json.load(open(os.path.join(folder, shard_index[0])))["weight_map"].values())
            problems += [f"{part}/{f} missing" for f in sorted(needed) if f not in files]
        elif part in ("transformer", "text_encoder", "vae") and not any(f.endswith(".safetensors") for f in files):
            problems.append(f"{part}/ has no weights")
    return problems


def yunet_ok():
    return os.path.exists(YUNET) and os.path.getsize(YUNET) > 100_000


def report():
    fp = flux_problems()
    print(f"  FLUX.2 klein 4B  : {'ready' if not fp else 'MISSING (' + '; '.join(fp[:3]) + ')'}")
    print(f"  face detector    : {'ready' if yunet_ok() else 'MISSING'}")
    return not fp and yunet_ok()


def fetch():
    os.makedirs(MODELS, exist_ok=True)
    if flux_problems():
        from huggingface_hub import snapshot_download
        print(f"  downloading {FLUX_ID} (about 16 GB, resumes if interrupted) ...", flush=True)
        snapshot_download(FLUX_ID, local_dir=FLUX_DIR, ignore_patterns=FLUX_SKIP)
    if not yunet_ok():
        print("  downloading face detector (230 KB) ...", flush=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET + ".part")
        os.replace(YUNET + ".part", YUNET)


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if report() else 1)
    try:
        fetch()
    except Exception as e:   # no internet, disk full, ...
        print(f"  could not fetch the models: {e}")
    sys.exit(0 if report() else 1)
