# protect.py: keep chosen things (default: faces) exactly as in the original.
# SAM 3 finds them from the words you type on the page; after the edit, those pixels are copied back.
# You decide what is protected, per edit. Leave it empty when the edit is about the face itself.
import os

import numpy as np
import cv2
from PIL import Image

import settings

_sam = {}


def load_sam3():
    if not _sam:
        from transformers import Sam3Model, Sam3Processor
        device = settings.perception_device()
        _sam["model"] = Sam3Model.from_pretrained(settings.SAM3_ID).to(device).eval()
        _sam["processor"] = Sam3Processor.from_pretrained(settings.SAM3_ID)
        _sam["device"] = device
    return _sam


def find_mask(image, text, threshold=None):
    """Union of every match for `text` (e.g. all faces). Returns (bool mask, number of matches)."""
    import torch
    sam = load_sam3()
    image = image.convert("RGB")
    inputs = sam["processor"](images=image, text=text, return_tensors="pt").to(sam["device"])
    with torch.no_grad():
        outputs = sam["model"](**inputs)
    result = sam["processor"].post_process_instance_segmentation(
        outputs, threshold=settings.SAM_THRESHOLD if threshold is None else threshold,
        mask_threshold=0.5, target_sizes=inputs.get("original_sizes").tolist())[0]
    masks = [m.cpu().numpy().astype(bool) for m in result["masks"]]
    W, H = image.size
    union = np.zeros((H, W), dtype=bool)
    for m in masks:
        union |= m
    return union, len(masks)


FACE_WORDS = {"face", "faces", "his face", "her face", "their face", "the face", "my face"}
_yunet = {}
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")   # MIT licence, 230 KB, no account needed


def sam3_available():
    """SAM 3 is gated: without an approved Hugging Face login it cannot load. Faces then use YuNet."""
    if not settings.USE_SAM3:
        _sam["error"] = "SAM 3 switched off (USE_SAM3=0)"
        return False
    try:
        load_sam3()
        return True
    except Exception as err:
        _sam["error"] = repr(err)[:300]
        return False


def detect_faces(image, details=False):
    """Face boxes [(x, y, w, h), ...] from OpenCV's YuNet detector (CPU, fast).
    details=True gives the raw rows: box + 5 landmarks (right eye, left eye, nose, mouth right, mouth left)."""
    if "det" not in _yunet:
        import urllib.request
        path = settings.YUNET_PATH or os.path.join(settings.OUTPUT_DIR, "face_detection_yunet.onnx")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not os.path.exists(path):
            urllib.request.urlretrieve(YUNET_URL, path)
        _yunet["det"] = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 5000)
    det = _yunet["det"]
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    det.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, faces = det.detect(bgr)
    if faces is None:
        return []
    return [tuple(float(v) for v in f[:14]) if details else tuple(float(v) for v in f[:4]) for f in faces]


def face_core_mask(faces, width, height):
    """The part of each face that makes it recognisable: eyebrows, eyes, nose, mouth, cheeks, chin.
    Built from the detector's landmarks, so hair, forehead top and anything worn on the head stay editable."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for f in faces:
        rx, ry, lx, ly, nx, ny, mrx, mry, mlx, mly = f[4:14]
        eye_y, mouth_y = (ry + ly) / 2, (mry + mly) / 2
        d = max(1.0, mouth_y - eye_y)          # eyes-to-mouth distance sets the scale
        e = max(1.0, abs(lx - rx))             # distance between the eyes
        x0, x1 = min(rx, lx) - 0.62 * e, max(rx, lx) + 0.62 * e
        y0, y1 = eye_y - 0.62 * d, mouth_y + 0.78 * d
        center = (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2)))
        axes = (max(1, int(round((x1 - x0) / 2))), max(1, int(round((y1 - y0) / 2))))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    return mask.astype(bool)


def refine_to_subject(image, mask, core_shrink=0.55):
    """Cut a rough kept area (an oval) down to the pixels that belong to the person, so background caught
    inside the oval is never copied back. OpenCV GrabCut, seeded with: inner part of the oval = person,
    far outside = background. Falls back to the oval if the cut looks wrong."""
    if not mask.any():
        return mask
    rgb = np.asarray(image.convert("RGB"))
    H, W = mask.shape
    out = np.zeros_like(mask)
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    for i in range(1, n):
        part = labels == i
        ys, xs = np.where(part)
        size = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
        pad = int(size * 0.6)
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        sub = part[y0:y1, x0:x1]
        gc = np.full(sub.shape, cv2.GC_BGD, np.uint8)
        gc[grow(sub, int(size * 0.25))] = cv2.GC_PR_BGD
        gc[sub] = cv2.GC_PR_FGD
        k = max(3, int(size * core_shrink / 2) | 1)
        core = cv2.erode(sub.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        gc[core] = cv2.GC_FGD
        try:
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(np.ascontiguousarray(rgb[y0:y1, x0:x1]), gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
            fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
        except cv2.error:
            fg = sub
        refined = sub & fg
        # keep the largest piece, fill small holes (eyes, teeth can look unlike skin)
        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(refined.astype(np.uint8))
        if cnt > 1:
            refined = lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        refined = cv2.morphologyEx(refined.astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool) & sub
        if refined.sum() < 0.5 * sub.sum():      # cut removed too much: not trustworthy
            refined = sub
        out[y0:y1, x0:x1] |= refined
    return out


def align_to_edit(original, edited, mask):
    """The model sometimes moves, shrinks or tilts the person. Copying the face back at its old place would
    then put it in the wrong spot. For each kept face: find the same face in the edit (YuNet landmarks), and if
    it moved, move/scale/rotate the original face (and its kept area) onto it.
    Returns (source picture, kept area in the edit's frame, notes)."""
    if not mask.any():
        return original, mask, {}
    W, H = original.size
    try:
        f_o = detect_faces(original, details=True)
        f_e = detect_faces(edited, details=True)
    except Exception as err:          # detector unavailable: keep the old place
        return original, mask, {"align": f"skipped ({type(err).__name__})"}
    o_arr = np.asarray(original.convert("RGB"))
    src = o_arr.copy()
    new_mask = np.zeros_like(mask)
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    notes = []
    for i in range(1, n):
        part = labels == i
        lm_o = _face_in(part, f_o)
        if lm_o is None:              # not a face (e.g. an edit-area part): keep as is
            new_mask |= part
            continue
        lm_e = _nearest_face(lm_o, f_e)
        if lm_e is None:
            new_mask |= part
            notes.append("face not found in the edit: kept at its old place")
            continue
        M, _ = cv2.estimateAffinePartial2D(lm_o, lm_e)
        if M is None:
            new_mask |= part
            continue
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        shift = float(np.hypot(*(lm_e.mean(0) - lm_o.mean(0))))
        angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        eye = float(np.linalg.norm(lm_o[0] - lm_o[1]))
        if shift < settings.ALIGN_MIN_SHIFT * eye and abs(scale - 1) < 0.03 and abs(angle) < 2:
            new_mask |= part
            notes.append("face did not move")
            continue
        warped = cv2.warpAffine(o_arr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m_w = cv2.warpAffine(part.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
        src[m_w] = warped[m_w]
        new_mask |= m_w
        notes.append(f"face moved {shift:.0f}px, scale {scale:.2f}, turn {angle:.1f} deg: aligned")
    return Image.fromarray(src), new_mask, {"align": notes}


def _landmarks(f):
    return np.array(f[4:14], dtype=np.float32).reshape(5, 2)


def _face_in(part, faces):
    """Landmarks of the detected face whose eyes/nose lie inside this kept part."""
    H, W = part.shape
    for f in faces:
        lm = _landmarks(f)
        x, y = int(round(lm[2, 0])), int(round(lm[2, 1]))       # nose tip
        if 0 <= x < W and 0 <= y < H and part[y, x]:
            return lm
    return None


def _nearest_face(lm, faces):
    """Same person in the edit: the face whose landmarks are closest, within one face width."""
    best, best_d = None, None
    size = float(np.linalg.norm(lm[0] - lm[1])) * 2.5
    for f in faces:
        other = _landmarks(f)
        d = float(np.linalg.norm(other.mean(0) - lm.mean(0)))
        if d < size and (best_d is None or d < best_d):
            best, best_d = other, d
    return best


def _masked_blur(arr, weight, sigma):
    """Blur that only averages pixels where weight > 0 (normalised convolution)."""
    w = weight.astype(np.float32)
    num = cv2.GaussianBlur(arr * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def match_light(original, edited, mask):
    """Give the kept area the edit's new lighting and colour without changing its features. In Lab colour:
      brightness (L): original + (smooth edit - smooth original)   -> new lighting, same face detail
      colour (a, b):  smooth edit colour + original colour detail x k -> the edit's colour cast; k shrinks to 0
                      when the edit removed colour (e.g. "black and white photo")
    Smoothing is done only over the kept area itself, so the background never leaks in.
    Returns the adjusted original and what was applied."""
    if not mask.any():
        return original.convert("RGB"), {}
    o = cv2.cvtColor(np.asarray(original.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    e = cv2.cvtColor(np.asarray(edited.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    out = o.copy()
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    shifts, colour = [], []
    for i in range(1, n):
        part = labels == i
        ys, xs = np.where(part)
        size = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
        sigma = max(2.0, settings.LIGHT_SMOOTH * size)
        grown = grow(part, settings.PROTECT_GROW_PX + settings.PROTECT_BLUR_PX)   # covers the soft edge too
        g_o, g_e = _masked_blur(o, grown, sigma), _masked_blur(e, grown, sigma)
        d_L = np.clip(g_e[..., 0] - g_o[..., 0], -settings.LIGHT_SHIFT_MAX, settings.LIGHT_SHIFT_MAX)
        det_o = o[..., 1:] - g_o[..., 1:]
        chroma_o = float(np.hypot(*(g_o[..., 1:][part] - 128).T).mean())
        chroma_e = float(np.hypot(*(g_e[..., 1:][part] - 128).T).mean())
        k = 1.0                                     # keep the face's own colour detail ...
        if chroma_e < chroma_o * (1 - settings.CHROMA_TOLERANCE):   # ... unless the edit drained colour
            k = chroma_e / max(chroma_o, 1e-3)
        out[..., 0][grown] = o[..., 0][grown] + d_L[grown]
        out[..., 1:][grown] = g_e[..., 1:][grown] + det_o[grown] * k
        shifts.append(round(float(d_L[part].mean()), 1))
        colour.append(round(k, 2))
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_LAB2RGB)), {"light_shift": shifts, "colour_detail": colour}


def face_boxes_to_mask(boxes, width, height, pad_x=0.12, pad_top=0.25, pad_bottom=0.08):
    """An ellipse per face box, padded so forehead, jaw and ears are covered."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in boxes:
        x0, x1 = x - pad_x * w, x + w + pad_x * w
        y0, y1 = y - pad_top * h, y + h + pad_bottom * h
        center = (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2)))
        axes = (max(1, int(round((x1 - x0) / 2))), max(1, int(round((y1 - y0) / 2))))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    return mask.astype(bool)


def protected_mask(image, protect_text):
    """Protected area for a comma-separated list such as "face" or "face, hands". Empty text = nothing protected.
    Uses SAM 3 when it is available; if not, faces are found with YuNet and other words are reported as not found."""
    W, H = image.size
    mask = np.zeros((H, W), dtype=bool)
    found = {}
    words = [w.strip() for w in (protect_text or "").split(",") if w.strip()]
    if not words:
        return mask, found
    use_sam = sam3_available()
    for word in words:
        if use_sam:
            m, n = find_mask(image, word)
        elif word.lower() in FACE_WORDS:
            if settings.FACE_AREA == "core":
                faces = detect_faces(image, details=True)
                m, n = face_core_mask(faces, W, H), len(faces)
                if settings.REFINE_FACE:
                    m = refine_to_subject(image, m)
            else:
                boxes = detect_faces(image)
                m, n = face_boxes_to_mask(boxes, W, H), len(boxes)
        else:
            m, n = np.zeros((H, W), dtype=bool), 0
        mask |= m
        found[word] = n
    return mask, found


def grow(mask, px):
    if px <= 0 or not mask.any():
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def soft_alpha(mask, grow_px=None, blur_px=None):
    """0..1 weights: 1 = take the original pixel.
    FEATHER_INSIDE (default): the soft edge lies just inside the kept area, so nothing outside it (for a face:
    the old background) is copied back; the inner part stays exactly 1.
    Otherwise: grown then blurred outward, and every pixel inside the mask stays exactly 1."""
    grow_px = settings.PROTECT_GROW_PX if grow_px is None else grow_px
    blur_px = settings.PROTECT_BLUR_PX if blur_px is None else blur_px
    if settings.FEATHER_INSIDE:
        if blur_px <= 0 or not mask.any():
            return mask.astype(np.float32)
        inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * (blur_px // 2) + 1, 2 * (blur_px // 2) + 1))).astype(np.float32)
        k = blur_px if blur_px % 2 == 1 else blur_px + 1
        a = cv2.GaussianBlur(inner, (k, k), 0)
        a[~mask] = 0.0
        a[cv2.erode(inner, np.ones((3, 3), np.uint8)).astype(bool)] = 1.0
        return np.clip(a, 0.0, 1.0)
    g = grow(mask, grow_px).astype(np.float32)
    if blur_px > 0 and g.any():
        k = blur_px if blur_px % 2 == 1 else blur_px + 1
        g = cv2.GaussianBlur(g, (k, k), 0)
    g[mask] = 1.0
    return np.clip(g, 0.0, 1.0)


def paste_protected(original, edited, mask, **kw):
    """final = original where protected, edited elsewhere, with a soft edge. Sizes must match."""
    if original.size != edited.size:
        raise ValueError(f"Sizes differ: {original.size} vs {edited.size}")
    if not mask.any():
        return edited.convert("RGB")
    a = soft_alpha(mask, **kw)[..., None]
    o = np.asarray(original.convert("RGB"), dtype=np.float32)
    e = np.asarray(edited.convert("RGB"), dtype=np.float32)
    out = o * a + e * (1.0 - a)
    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8))


def overlay(image, mask, colour=(0, 160, 255), opacity=0.45):
    """Show the protected area in blue on the photo."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    arr[mask] = arr[mask] * (1 - opacity) + np.array(colour, dtype=np.float32) * opacity
    return Image.fromarray(arr.astype(np.uint8))
