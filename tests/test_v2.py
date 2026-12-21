# Offline tests for v2 (no GPU, no model downloads). Run:  python3 tests/test_v2.py
# Needs NumPy, OpenCV and Pillow. The models are replaced by stand-ins where needed.
import os
import sys
import tempfile
import traceback

import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "editor"))

import settings  # noqa: E402
import engine  # noqa: E402
import protect  # noqa: E402
import measure  # noqa: E402
import evalset  # noqa: E402


def noise_image(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def box(w, h, x0, y0, x1, y1):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def test_working_size_multiple_of_16_and_max_pixels():
    for w, h in [(4000, 3000), (1024, 1024), (640, 480), (333, 777), (5000, 600)]:
        W, H = engine.working_size(w, h)
        assert W % 16 == 0 and H % 16 == 0, (w, h, W, H)
        assert W * H <= settings.MAX_PIXELS, (w, h, W, H)
        assert abs(W / H - w / h) < 0.05 * (w / h), (w, h, W, H)   # shape kept


def test_working_size_never_enlarges():
    assert engine.working_size(640, 480) == (640, 480)


def test_paste_keeps_protected_pixels_exact():
    orig, edit = noise_image(200, 150, 1), noise_image(200, 150, 2)
    m = box(200, 150, 50, 40, 120, 100)
    out = np.asarray(protect.paste_protected(orig, edit, m))
    inner = ~protect.grow(~m, settings.PROTECT_BLUR_PX)      # inside feathering: inner part exact
    assert (out[inner] == np.asarray(orig)[inner]).all()
    assert (out[~m] == np.asarray(edit)[~m]).all()         # and nothing outside the mask is copied back


def test_paste_far_pixels_come_from_edit():
    orig, edit = noise_image(200, 150, 1), noise_image(200, 150, 2)
    m = box(200, 150, 50, 40, 120, 100)
    out = np.asarray(protect.paste_protected(orig, edit, m))
    far = ~protect.grow(m, settings.PROTECT_GROW_PX + settings.PROTECT_BLUR_PX + 2)
    assert (out[far] == np.asarray(edit)[far]).all()


def test_paste_with_empty_mask_returns_edit():
    orig, edit = noise_image(64, 48, 1), noise_image(64, 48, 2)
    out = protect.paste_protected(orig, edit, np.zeros((48, 64), bool))
    assert (np.asarray(out) == np.asarray(edit)).all()


def test_paste_rejects_size_mismatch():
    try:
        protect.paste_protected(noise_image(64, 48), noise_image(65, 48), np.zeros((48, 64), bool))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_soft_alpha_range_and_inside_is_one():
    m = box(100, 80, 30, 20, 60, 50)
    saved = settings.FEATHER_INSIDE
    try:
        settings.FEATHER_INSIDE = False                      # outward edge: whole mask exactly 1
        a = protect.soft_alpha(m)
        assert a.min() >= 0 and a.max() <= 1 and (a[m] == 1).all() and a[0, 0] == 0
        settings.FEATHER_INSIDE = True                       # inside edge: nothing outside, inner part exactly 1
        a = protect.soft_alpha(m)
        inner = ~protect.grow(~m, settings.PROTECT_BLUR_PX)
        assert a.min() >= 0 and a.max() <= 1 and (a[~m] == 0).all() and (a[inner] == 1).all()
    finally:
        settings.FEATHER_INSIDE = saved


def test_diff_and_summary_no_change():
    img = noise_image(80, 60)
    s = measure.summarise(img, img, img, box(80, 60, 10, 10, 30, 30))
    assert s["changed_pct"] == 0 and s["protected_drift"] == 0 and s["protected_final"] == 0 and s["seam_diff"] == 0


def test_summary_counts_change_and_drift():
    orig = Image.new("RGB", (100, 100), (100, 100, 100))
    raw = Image.new("RGB", (100, 100), (200, 100, 100))          # model changed everything by 100
    m = box(100, 100, 0, 0, 50, 100)                             # left half protected
    final = protect.paste_protected(orig, raw, m, grow_px=0, blur_px=0)
    s = measure.summarise(orig, raw, final, m)
    assert s["protected_drift"] == 100.0
    assert s["protected_final"] == 0.0
    assert abs(s["changed_pct"] - 50.0) < 0.01
    assert s["seam_diff"] > settings.SEAM_LIMIT                  # flat raw, hard step in final: join visible


def test_summary_without_protection():
    img = noise_image(40, 30)
    s = measure.summarise(img, img, img, None)
    assert s["protected_drift"] is None and s["protected_pct_of_photo"] == 0.0


def test_change_map_size():
    a, b = noise_image(90, 70, 1), noise_image(90, 70, 2)
    assert measure.change_map_image(a, b).size == (90, 70)


def test_ring_is_outside_mask():
    m = box(50, 50, 20, 20, 30, 30)
    r = measure.ring(m, 3)
    assert r.any() and not (r & m).any()


def test_looks_broken():
    assert engine.looks_broken(Image.new("RGB", (32, 32), (0, 0, 0)))
    assert not engine.looks_broken(noise_image(32, 32))


def test_read_cases_and_errors():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cases.csv")
        with open(p, "w") as fh:
            fh.write("image,instruction,protect,expect\nman.jpg, make him a soldier ,face,uniform; same face\n"
                     "car.png,remove the car,,empty road\n")
        cases = evalset.read_cases(p)
        assert len(cases) == 2 and cases[0]["instruction"] == "make him a soldier"
        assert cases[1]["protect"] == "" and cases[0]["id"] == "case001"
        with open(p, "w") as fh:
            fh.write("image,instruction\nx.jpg,\n")
        try:
            evalset.read_cases(p)
        except ValueError:
            return
    raise AssertionError("expected ValueError for an empty instruction")


def test_sheet_builds():
    s = evalset.sheet([("a", noise_image(100, 50)), ("b", noise_image(60, 90))], tile_height=64)
    assert s.size[1] == 64 + 28


def test_run_edit_with_stand_ins():
    """Whole pipeline with a fake model and fake SAM 3: protected pixels must come out exact."""
    orig = noise_image(160, 120, 3)
    face = box(160, 120, 60, 20, 100, 60)
    saved = engine.generate, protect.protected_mask, settings.MATCH_LIGHT
    try:
        settings.MATCH_LIGHT = False
        engine.generate = lambda image, instruction, seed, **kw: noise_image(*image.size, seed=seed + 10)
        protect.protected_mask = lambda image, text: (face if text else np.zeros_like(face), {"face": 1})
        versions, pmask, found = engine.run_edit(orig, "make him a soldier", "face", seeds=(0, 1))
        assert len(versions) == 2 and found == {"face": 1}
        inner = ~protect.grow(~face, settings.PROTECT_BLUR_PX)   # the soft edge sits just inside the face
        for v in versions:
            assert (np.asarray(v["final"])[inner] == np.asarray(orig)[inner]).all()
            assert v["info"]["protected_final"] < v["info"]["protected_drift"] / 2 and v["info"]["protected_drift"] > 0
        versions, pmask, _ = engine.run_edit(orig, "make it night", "", seeds=(0,))
        assert not pmask.any() and versions[0]["info"]["protected_drift"] is None
        try:
            engine.run_edit(orig, "   ", "face")
        except ValueError:
            pass
        else:
            raise AssertionError("empty instruction should be refused")
        settings.MATCH_LIGHT = True   # with lighting match the face changes colour only: still close, not exact
        versions, _, _ = engine.run_edit(orig, "make him a soldier", "face", seeds=(0,))
        assert "light_shift" in versions[0]["info"]
    finally:
        engine.generate, protect.protected_mask, settings.MATCH_LIGHT = saved


def _with_stand_ins(fn, gen):
    saved = engine.generate, protect.protected_mask
    try:
        engine.generate = gen
        protect.protected_mask = lambda image, text: (np.zeros((image.size[1], image.size[0]), bool), {})
        return fn()
    finally:
        engine.generate, protect.protected_mask = saved


def test_edit_area_keeps_outside_exact():
    orig = noise_image(120, 90, 4)
    area = box(120, 90, 30, 20, 80, 60)
    def run():
        versions, pmask, _ = engine.run_edit(orig, "add a hat", "", seeds=(0,), edit_area=area, auto_retry=False)
        out, o = np.asarray(versions[0]["final"]), np.asarray(orig)
        assert (out[~area] == o[~area]).all()          # outside the box: identical
        assert (out[area] != o[area]).any()             # inside: changed
        assert (pmask == ~area).all()
    _with_stand_ins(run, lambda image, instruction, seed, **kw: noise_image(*image.size, seed=seed + 20))


def test_everything_kept_is_refused():
    orig = noise_image(40, 30)
    def run():
        try:
            engine.run_edit(orig, "x", "", edit_area=np.zeros((30, 40), bool))
        except engine.EditError:
            return
        raise AssertionError("empty area should be refused")
    _with_stand_ins(run, lambda image, instruction, seed, **kw: image)


def test_retry_on_blank_then_success():
    orig = noise_image(64, 48, 5)
    calls = []
    def gen(image, instruction, seed, **kw):
        calls.append(seed)
        return Image.new("RGB", image.size, (0, 0, 0)) if seed == 0 else noise_image(*image.size, seed=seed)
    def run():
        versions, _, _ = engine.run_edit(orig, "x", "", seeds=(0,), auto_retry=True)
        info = versions[0]["info"]
        assert calls == [0, 1], calls
        assert info["problem"] is None and info["tries"][0]["reason"] == "blank output" and versions[0]["seed"] == 1
    _with_stand_ins(run, gen)


def test_retry_stops_after_limit():
    orig = noise_image(64, 48, 5)
    calls = []
    def gen(image, instruction, seed, **kw):
        calls.append(seed)
        return Image.new("RGB", image.size, (0, 0, 0))
    def run():
        versions, _, _ = engine.run_edit(orig, "x", "", seeds=(0,), auto_retry=True)
        assert len(calls) == 1 + settings.MAX_RETRIES
        assert versions[0]["info"]["problem"] == "blank output"
    _with_stand_ins(run, gen)


def test_open_photo_applies_exif_rotation():
    import io
    img = noise_image(60, 40)
    exif = img.getexif()
    exif[0x0112] = 6                                    # "rotate 90" as phones store it
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    assert engine.open_photo(buf).size == (40, 60)


def test_png_is_tagged():
    import io
    data = engine.png_bytes(noise_image(16, 16), {"seed": 1})
    im = Image.open(io.BytesIO(data))
    assert im.text.get("ai_edited") == "true" and '"seed": 1' in im.text.get("edit_record", "")


def test_face_boxes_to_mask_covers_box_and_padding():
    m = protect.face_boxes_to_mask([(40.0, 30.0, 20.0, 30.0)], 120, 100)
    assert m[45, 50] and m[30 - 5, 50]        # centre and forehead (above the box) covered
    assert not m[5, 5] and not m[95, 110]      # far away not covered


def test_protected_mask_without_sam_uses_faces_only():
    saved = protect.sam3_available, protect.detect_faces
    try:
        protect.sam3_available = lambda: False
        # box + landmarks: eyes at y=16, mouth at y=24
        protect.detect_faces = lambda image, details=False: [
            (10.0, 10.0, 20.0, 20.0, 15.0, 16.0, 25.0, 16.0, 20.0, 20.0, 16.0, 24.0, 24.0, 24.0)
            if details else (10.0, 10.0, 20.0, 20.0)]
        m, found = protect.protected_mask(noise_image(80, 60), "face, hands")
        assert found == {"face": 1, "hands": 0} and m.any()
        m, found = protect.protected_mask(noise_image(80, 60), "")
        assert found == {} and not m.any()
    finally:
        protect.sam3_available, protect.detect_faces = saved


def test_face_core_mask_stays_below_forehead():
    f = (0, 0, 0, 0, 40.0, 50.0, 60.0, 50.0, 50.0, 60.0, 42.0, 70.0, 58.0, 70.0)   # eyes y=50, mouth y=70
    m = protect.face_core_mask([f], 100, 120)
    ys = np.where(m.any(1))[0]
    assert m[60, 50] and ys.min() >= 50 - 0.62 * 20 - 1 and ys.max() <= 70 + 0.78 * 20 + 1


def test_match_light_moves_colour_keeps_detail():
    rng = np.random.default_rng(0)
    base = rng.integers(60, 140, (64, 64, 3)).astype(np.uint8)
    orig = Image.fromarray(base)
    brighter = Image.fromarray(np.clip(base.astype(int) + 40, 0, 255).astype(np.uint8))
    mask = np.zeros((64, 64), bool); mask[16:48, 16:48] = True
    relit, info = protect.match_light(orig, brighter, mask)
    a, b = np.asarray(relit, float)[mask], np.asarray(orig, float)[mask]
    assert a.mean() > b.mean() + 20                              # took on the new brightness
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.95         # same detail pattern
    assert info["light_shift"]


def test_edit_area_stays_exact_with_light_match():
    orig = noise_image(80, 60, 5)
    area = np.zeros((60, 80), bool); area[10:50, 20:70] = True
    face = np.zeros((60, 80), bool); face[15:30, 15:35] = True     # face crosses the area's edge
    saved = engine.generate, protect.protected_mask, settings.MATCH_LIGHT
    try:
        settings.MATCH_LIGHT = True
        engine.generate = lambda image, instruction, seed, **kw: Image.fromarray(
            np.clip(np.asarray(image).astype(int) + 50, 0, 255).astype(np.uint8))
        protect.protected_mask = lambda image, text: (face, {"face": 1})
        v = engine.run_edit(orig, "brighter", "face", seeds=(0,), edit_area=area)[0][0]
        assert (np.asarray(v["final"])[~area] == np.asarray(orig)[~area]).all()
    finally:
        engine.generate, protect.protected_mask, settings.MATCH_LIGHT = saved


def test_seam_score_low_for_clean_join_high_for_halo():
    yy, xx = np.mgrid[0:120, 0:120]
    raw = Image.fromarray(np.stack([xx, yy, xx * 0 + 90], 2).astype(np.uint8) + 60)   # smooth picture
    m = (((xx - 60) / 30.0) ** 2 + ((yy - 60) / 36.0) ** 2) <= 1
    clean = raw.copy()
    halo = np.asarray(raw).copy(); halo[protect.grow(m, 5) & ~m] = 250                  # bright ring
    halo[m] = np.asarray(raw)[m]
    assert measure.seam_score(raw, clean, m) == 0.0
    assert measure.seam_score(raw, Image.fromarray(halo), m) > settings.SEAM_LIMIT


def test_refine_to_subject_drops_background():
    img = np.full((160, 160, 3), 235, np.uint8)                       # white wall
    yy, xx = np.mgrid[0:160, 0:160]
    face = (((xx - 80) / 30.0) ** 2 + ((yy - 80) / 40.0) ** 2) <= 1
    img[face] = (150, 105, 80)                                        # skin-coloured face
    oval = (((xx - 80) / 42.0) ** 2 + ((yy - 80) / 44.0) ** 2) <= 1   # too wide: catches wall
    r = protect.refine_to_subject(Image.fromarray(img), oval)
    wall_in_oval = oval & ~face
    assert (r & wall_in_oval).sum() < 0.1 * wall_in_oval.sum() and (r & face).sum() > 0.9 * face.sum()


def test_align_moves_kept_face_to_where_the_model_put_it():
    orig = noise_image(200, 200, 7)
    part = box(200, 200, 60, 60, 120, 120)
    lm = [80.0, 80.0, 110.0, 80.0, 95.0, 95.0, 85.0, 110.0, 105.0, 110.0]   # eyes, nose, mouth
    moved = [v + 20 for v in lm]                                         # model shifted the face by 20 px
    saved = protect.detect_faces
    try:
        protect.detect_faces = lambda image, details=False: (
            [(0, 0, 0, 0, *lm)] if image is orig else [(0, 0, 0, 0, *moved)])
        src, m, info = protect.align_to_edit(orig, noise_image(200, 200, 8), part)
        assert m[100, 100] and m[135, 135] and not m[65, 65]             # kept area moved by ~20 px
        assert (np.asarray(src)[100:120, 100:120] == np.asarray(orig)[80:100, 80:100]).all()
        assert "aligned" in info["align"][0]
        protect.detect_faces = lambda image, details=False: [(0, 0, 0, 0, *lm)]   # did not move
        src, m, info = protect.align_to_edit(orig, noise_image(200, 200, 8), part)
        assert (m == part).all() and info["align"] == ["face did not move"]
    finally:
        protect.detect_faces = saved


def test_match_light_drains_colour_for_black_and_white_edits():
    rng = np.random.default_rng(1)
    face = np.clip(np.array([180, 120, 90]) + rng.normal(0, 12, (64, 64, 3)), 0, 255).astype(np.uint8)
    orig = Image.fromarray(face)
    grey = Image.fromarray(np.repeat(np.asarray(orig.convert("L"))[..., None], 3, 2))
    m = np.zeros((64, 64), bool); m[12:52, 12:52] = True
    out, info = protect.match_light(orig, grey, m)
    lab = cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2LAB).astype(float)[m]
    assert np.hypot(lab[:, 1] - 128, lab[:, 2] - 128).mean() < 4 and info["colour_detail"][0] < 0.2


def test_face_change_low_for_same_face_high_for_changed_face():
    orig = noise_image(80, 80, 3)
    m = np.zeros((80, 80), bool); m[20:60, 20:60] = True
    assert engine.face_change(orig, orig, m) == 0.0
    changed = np.asarray(orig).copy(); changed[30:45, 22:58] = 0          # dark band over the "eyes"
    assert engine.face_change(orig, Image.fromarray(changed), m) > settings.FACE_CHANGE_HINT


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
    print(f"\n{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
