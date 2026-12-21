# app.py: the v2 web page (Streamlit). Start with:  streamlit run app.py
# The page only calls engine.py / protect.py / measure.py, so the same file runs on Kaggle or a server.
#
# Flow: upload -> type a change -> (optional) what to keep, area to change -> Edit -> pick a version
# -> keep editing from it, or undo back to any earlier step -> download.
import json
import os
import time

import numpy as np
import streamlit as st

import settings
import engine
import protect
import measure

st.set_page_config(page_title=f"AI image editor v{settings.VERSION}", layout="wide")


@st.cache_resource(show_spinner="Loading the models. The first time takes several minutes...")
def load_models():
    engine.load_editor()
    protect.sam3_available()   # SAM 3 if the login allows it; faces fall back to YuNet otherwise
    return True


def log(record):
    os.makedirs(settings.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(settings.OUTPUT_DIR, "log.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")


def box_mask(w, h, x0, x1, y0, y1):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


ACCESS_CODE = os.environ.get("APP_CODE", "")
if ACCESS_CODE and st.session_state.get("access") != ACCESS_CODE:
    st.title("AI image editor")
    code = st.text_input("Access code", type="password")
    if code == ACCESS_CODE:
        st.session_state["access"] = code
        st.rerun()
    if code:
        st.error("Wrong code.")
    st.stop()

st.title("AI image editor")
st.caption(f"Version {settings.VERSION}")
st.caption("Type the change the way you would say it. Anything under 'Keep unchanged' is copied back from your photo "
           "exactly. Every result is AI-edited and shows what changed.")
load_models()

# ---- Session state: history is a list of steps; each step has an image and how it was made ----
ss = st.session_state
ss.setdefault("history", [])      # [{"image", "label", "record"}]
ss.setdefault("pos", -1)          # index of the current step
ss.setdefault("candidates", None)
ss.setdefault("photo_key", None)

with st.sidebar:
    st.header("Settings")
    num_versions = st.slider("Versions per edit", 1, 3, 2)
    first_seed = st.number_input("First seed", min_value=0, max_value=1_000_000, value=0, step=1)
    auto_retry = st.checkbox("Retry automatically if a result is blank or its edge shows", value=True)
    st.markdown("**Try plain sentences**\n\n- make him look like a soldier\n- clean up the background\n"
                "- make it evening\n- give her a nicer jacket\n- remove the people in the back")
    if ss.history:
        st.header("History")
        for i, step in enumerate(ss.history):
            marker = "→ " if i == ss.pos else ""
            if st.button(f"{marker}{i}. {step['label']}", key=f"hist{i}", width="stretch"):
                ss.pos, ss.candidates = i, None
                st.rerun()

uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])
if uploaded is None:
    st.info("Upload a photo to start.")
    st.stop()
key = f"{uploaded.name}-{uploaded.size}"
if ss.photo_key != key:
    try:
        first = engine.open_photo(uploaded)
    except Exception as err:
        st.error(f"This photo could not be opened: {err}")
        st.stop()
    ss.photo_key, ss.history, ss.pos, ss.candidates = key, [{"image": first, "label": "original", "record": {}}], 0, None

current = ss.history[ss.pos]["image"]
W, H = current.size

top_l, top_r = st.columns([3, 2])
with top_r:
    st.image(current, caption=f"Current: step {ss.pos} ({ss.history[ss.pos]['label']})", width="stretch")
    c1, c2 = st.columns(2)
    if c1.button("Undo", disabled=ss.pos == 0, width="stretch"):
        ss.pos, ss.candidates = ss.pos - 1, None
        st.rerun()
    c2.download_button("Download current", engine.png_bytes(current, ss.history[ss.pos]["record"]),
                       file_name=f"edited_step{ss.pos}.png", mime="image/png", width="stretch")

with top_l:
    instruction = st.text_input("What should change?", placeholder="make him look like a soldier")
    protect_text = st.text_input(
        "Keep unchanged (comma-separated, empty = nothing)", value=settings.PROTECT_DEFAULT,
        help="Faces are found automatically and kept as they are (they take on the new lighting only). Clear this box when the change is about the face itself, e.g. \"make him smile\".")
    with st.expander("Optional: only change inside an area"):
        use_area = st.checkbox("Only change inside this box (everything outside stays exactly the same)")
        a1, a2 = st.columns(2)
        x0, x1 = a1.slider("Left and right edge", 0, W, (W // 4, 3 * W // 4))
        y0, y1 = a2.slider("Top and bottom edge", 0, H, (H // 4, 3 * H // 4))
        area = box_mask(W, H, x0, x1, y0, y1) if use_area else None
        if use_area:
            st.image(protect.overlay(current, area, colour=(255, 80, 0)), caption="Orange = may change", width=360)
    go = st.button("Edit", type="primary", disabled=not instruction.strip())

if go:
    with st.spinner(f"Editing ({num_versions} version(s)). About 5 s per version (the very first edit also loads the model, 2-4 min)..."):
        t0 = time.time()
        try:
            versions, pmask, found = engine.run_edit(
                current, instruction, protect_text, seeds=range(int(first_seed), int(first_seed) + num_versions),
                edit_area=area, auto_retry=auto_retry)
        except engine.EditError as err:
            st.error(str(err))
            st.stop()
        except Exception as err:
            st.error(f"Something went wrong: {type(err).__name__}: {err}")
            log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "error": repr(err), "instruction": instruction})
            st.stop()
    ss.candidates = dict(versions=versions, mask=pmask, found=found, instruction=instruction,
                         protect=protect_text, area=use_area, base=ss.pos)
    log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "photo": uploaded.name, "step": ss.pos,
         "instruction": instruction, "protect": protect_text, "found": found, "area": use_area,
         "model": settings.EDIT_MODEL_ID, "seconds_total": round(time.time() - t0, 1),
         "results": [v["info"] for v in versions]})

cand = ss.candidates
if not cand or cand["base"] != ss.pos:
    st.stop()

st.divider()
for word, n in cand["found"].items():
    if n == 0:
        st.warning(f"'{word}' was not found in the photo, so it was not protected.")
if cand["found"] and any(cand["found"].values()):
    st.image(protect.overlay(current, cand["mask"]), caption="Kept exactly (blue)", width=360)

st.subheader("Pick a result")
cols = st.columns(len(cand["versions"]))
for col, v in zip(cols, cand["versions"]):
    info = v["info"]
    with col:
        st.image(v["final"], caption=f"seed {v['seed']}", width="stretch")
        with st.expander("What changed"):
            st.image(measure.change_map_image(current, v["final"]), caption="bright = changed more", width="stretch")
            st.image(v["raw"], caption="model output before copying kept areas back", width="stretch")
        line = f"Changed **{info['changed_pct']}%** of the photo · {info['seconds']} s"
        if info.get("protected_drift") is not None:
            line += f" · kept area edge check: **{info['seam_diff']}**"
        st.markdown(line)
        if len(info.get("tries", [])) > 1:
            st.caption("Retried: " + ", ".join(f"seed {t['seed']} ({t['reason']})" for t in info["tries"][:-1]))
        if info.get("problem"):
            st.warning(f"Still has a problem: {info['problem']}. Try another seed or change the settings.")
        def use(image, keep, label_extra=""):
            ss.history = ss.history[: ss.pos + 1] + [{
                "image": image, "label": (cand["instruction"][:40] + label_extra),
                "record": {"instruction": cand["instruction"], "seed": v["seed"], "keep": keep,
                           "model": settings.EDIT_MODEL_ID, "from_step": ss.pos}}]
            ss.pos, ss.candidates = len(ss.history) - 1, None
            st.rerun()

        if st.button("Use this one", key=f"use{v['seed']}", type="primary", width="stretch"):
            use(v["final"], cand["protect"])
        fc = info.get("face_change")
        if fc is not None and fc >= settings.FACE_CHANGE_HINT:
            st.info(f"The model changed the face itself here ({fc}% of it). If your request is about the face "
                    "(glasses, expression, make-up...), keeping the face has undone part of it. "
                    "Here is the model's own version:")
            st.image(v["raw"], caption="model's version (face as the model drew it)", width="stretch")
        if fc is not None and st.button("Use the model's version (face not kept)", key=f"raw{v['seed']}",
                                        width="stretch"):
            use(v["raw"], "", " (model's face)")
st.caption("'Use this one' makes it the current photo, so the next edit builds on it. Undo or History goes back.")
