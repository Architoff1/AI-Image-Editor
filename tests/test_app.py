# Runs the Streamlit page headless with stand-in models (no GPU). Run:  python3 tests/test_app.py
# Checks the whole flow: upload -> edit -> 2 versions -> use one -> edit again -> undo -> history.
import io
import os
import sys
import traceback

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "editor")
sys.path.insert(0, SRC)

import engine  # noqa: E402
import protect  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

# Stand-ins for the models: same functions the page calls, no downloads.
engine.load_editor = lambda: None
protect.load_sam3 = lambda: None
engine.generate = lambda image, instruction, seed, **kw: Image.fromarray(
    np.random.default_rng(seed).integers(0, 256, (image.size[1], image.size[0], 3), dtype=np.uint8))


def fake_mask(image, text):
    m = np.zeros((image.size[1], image.size[0]), bool)
    if text:
        m[10:30, 20:40] = True
    return m, ({w.strip(): 1 for w in text.split(",") if w.strip()} if text else {})


protect.protected_mask = fake_mask
import settings  # noqa: E402
settings.MATCH_LIGHT = False   # page tests check exact copy-back; lighting match has its own test

buf = io.BytesIO()
Image.fromarray(np.full((80, 100, 3), 120, np.uint8)).save(buf, format="PNG")
PHOTO = buf.getvalue()


def new_app():
    at = AppTest.from_file(os.path.join(SRC, "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def upload(at):
    at.file_uploader[0].upload("test.png", PHOTO, "image/png").run()
    assert not at.exception, at.exception


def click(at, label):
    for b in at.button:
        if b.label == label:
            b.click().run()
            assert not at.exception, at.exception
            return
    raise AssertionError(f"no button '{label}': {[b.label for b in at.button]}")


def test_start_page():
    at = new_app()
    assert any("Upload a photo" in i.value for i in at.info)


def test_edit_then_use_then_undo():
    at = new_app()
    upload(at)
    assert at.session_state["pos"] == 0 and len(at.session_state["history"]) == 1
    at.text_input[0].input("make him look like a soldier").run()
    click(at, "Edit")
    cand = at.session_state["candidates"]
    assert cand and len(cand["versions"]) == 2, cand
    # face pixels are exactly the original in every version
    orig = np.asarray(at.session_state["history"][0]["image"])
    for v in cand["versions"]:
        assert (np.asarray(v["final"])[14:26, 24:36] == orig[14:26, 24:36]).all()   # inner part of the kept box
    click(at, "Use this one")
    assert at.session_state["pos"] == 1 and len(at.session_state["history"]) == 2
    # second edit builds on step 1
    at.text_input[0].input("make it evening").run()
    click(at, "Edit")
    click(at, "Use this one")
    assert at.session_state["pos"] == 2
    click(at, "Undo")
    assert at.session_state["pos"] == 1
    # history button jumps to the original
    for b in at.sidebar.button:
        if b.label.endswith("original"):
            b.click().run()
            break
    assert at.session_state["pos"] == 0


def test_edit_inside_area_only():
    at = new_app()
    upload(at)
    at.text_input[0].input("add a hat").run()
    at.text_input[1].input("").run()                       # nothing protected by word
    for c in at.checkbox:
        if c.label.startswith("Only change inside"):
            c.check().run()
    click(at, "Edit")
    cand = at.session_state["candidates"]
    orig = np.asarray(at.session_state["history"][0]["image"])
    area = np.zeros(orig.shape[:2], bool)
    area[80 // 4: 3 * 80 // 4, 100 // 4: 3 * 100 // 4] = True
    for v in cand["versions"]:
        assert (np.asarray(v["final"])[~area] == orig[~area]).all()


def test_access_code_gate():
    os.environ["APP_CODE"] = "s3cret"
    try:
        at = new_app()
        assert not at.file_uploader, "uploader must be hidden before the code is entered"
        at.text_input[0].input("wrong").run()
        assert any("Wrong code" in e.value for e in at.error)
        at.text_input[0].input("s3cret").run()
        assert at.file_uploader, "uploader should show after the right code"
    finally:
        del os.environ["APP_CODE"]


def test_error_is_shown_not_crash():
    saved = engine.generate
    def boom(*a, **k):
        raise RuntimeError("model exploded")
    engine.generate = boom
    try:
        at = new_app()
        upload(at)
        at.text_input[0].input("anything").run()
        click(at, "Edit")
        assert any("model exploded" in e.value for e in at.error), [e.value for e in at.error]
    finally:
        engine.generate = saved


def test_face_change_hint_and_models_version():
    """Random stand-in edits change the kept face a lot: the page must say so and let you take the model's face."""
    at = new_app()
    upload(at)
    at.text_input[0].input("give him sunglasses").run()
    click(at, "Edit")
    v = at.session_state["candidates"]["versions"][0]
    assert v["info"]["face_change"] >= settings.FACE_CHANGE_HINT, v["info"]
    assert any("changed the face itself" in i.value for i in at.info)
    labels = [b.label for b in at.button]
    assert labels.count("Use the model's version (face not kept)") == 2, labels
    raw = np.asarray(v["raw"])
    next(b for b in at.button if b.label == "Use the model's version (face not kept)").click().run()
    assert not at.exception, at.exception
    cur = at.session_state["history"][at.session_state["pos"]]
    assert (np.asarray(cur["image"]) == raw).all() and cur["label"].endswith("(model's face)")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS ", name)
        except Exception:
            failed += 1
            print("FAIL ", name)
            traceback.print_exc()
    print(f"\n{len(tests) - failed} of {len(tests)} page tests passed")
    sys.exit(1 if failed else 0)
