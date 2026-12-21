# evalset.py: run the same test cases every time, save every picture and every number.
# This is EXP-001: your real failure photos, typed the way a normal person would type them.
#
# cases.csv columns (one row per test):
#   image        file name inside the images folder
#   instruction  exactly what a person would type, vague is fine ("make him look professional")
#   protect      what must stay the same, comma-separated ("face"); empty = nothing protected
#   expect       what a correct result looks like, in your words (for the human check)
import csv
import json
import os
import time

from PIL import Image, ImageDraw

import settings
import engine
import measure


def read_cases(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]
    cases = []
    for i, r in enumerate(rows, 1):
        if not r.get("image") or not r.get("instruction"):
            raise ValueError(f"cases.csv row {i}: 'image' and 'instruction' are required")
        cases.append({"id": f"case{i:03d}", "image": r["image"], "instruction": r["instruction"],
                      "protect": r.get("protect", ""), "expect": r.get("expect", "")})
    return cases


def label(image, text, height=28):
    """Image with a caption bar on top."""
    w, h = image.size
    out = Image.new("RGB", (w, h + height), "white")
    out.paste(image.convert("RGB"), (0, height))
    ImageDraw.Draw(out).text((6, 6), text, fill="black")
    return out


def sheet(panels, tile_height=384):
    """Pictures side by side, all scaled to the same height."""
    scaled = []
    for title, img in panels:
        w, h = img.size
        img = img.resize((max(1, int(w * tile_height / h)), tile_height))
        scaled.append(label(img, title))
    W = sum(p.size[0] for p in scaled) + 8 * (len(scaled) - 1)
    out = Image.new("RGB", (W, scaled[0].size[1]), "white")
    x = 0
    for p in scaled:
        out.paste(p, (x, 0))
        x += p.size[0] + 8
    return out


def provenance():
    import diffusers
    import transformers
    import torch
    return {"model": settings.EDIT_MODEL_ID, "dtype": settings.EDIT_DTYPE, "steps": settings.EDIT_STEPS,
            "guidance": settings.EDIT_GUIDANCE, "protect_model": settings.SAM3_ID,
            "diffusers": diffusers.__version__, "transformers": transformers.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def run_v2(cases, images_dir, out_dir, seeds=(0,)):
    """Run every case through v2. Saves pictures and results_v2.csv. Returns the list of result rows."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "provenance_v2.json"), "w") as fh:
        json.dump(provenance(), fh, indent=2)
    rows = []
    for c in cases:
        image = engine.open_photo(os.path.join(images_dir, c["image"]))
        try:
            versions, pmask, found = engine.run_edit(image, c["instruction"], c["protect"], seeds=seeds)
        except Exception as err:          # record the failure and keep going: a failure is a result too
            rows.append({**c, "status": "error", "error": str(err)})
            print(c["id"], "ERROR", err)
            continue
        for v in versions:
            stem = f"{c['id']}_seed{v['seed']}"
            v["final"].save(os.path.join(out_dir, stem + "_v2.png"))
            v["raw"].save(os.path.join(out_dir, stem + "_v2_raw.png"))
            measure.change_map_image(image, v["final"]).save(os.path.join(out_dir, stem + "_v2_change.png"))
            rows.append({**c, "status": "ok", "found": json.dumps(found), **v["info"]})
            print(c["id"], v["seed"], v["info"])
        c["_protect_mask"] = pmask
    write_csv(rows, os.path.join(out_dir, "results_v2.csv"))
    return rows


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if not k.startswith("_") and k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
