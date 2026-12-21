# measure.py: what actually changed between the original and the result. No model needed.
# These numbers are how we judge an edit by what happened, not by how it looks at a glance.
import numpy as np
import cv2
from PIL import Image

import settings


def to_array(image):
    return np.asarray(image.convert("RGB"), dtype=np.int16)


def diff_map(original, edited):
    """Per-pixel change: the largest colour difference at each pixel (0-255). Both images must be the same size."""
    if original.size != edited.size:
        raise ValueError(f"Sizes differ: {original.size} vs {edited.size}")
    return np.abs(to_array(original) - to_array(edited)).max(axis=2).astype(np.uint8)


def change_map_image(original, edited):
    """A picture of what changed: dark = unchanged, bright yellow/red = changed a lot."""
    d = diff_map(original, edited)
    heat = cv2.applyColorMap(np.clip(d.astype(np.int32) * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))


def ring(mask, width_px):
    """The band of pixels just outside a mask (where a seam would show)."""
    if not mask.any() or width_px <= 0:
        return np.zeros_like(mask)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width_px + 1, 2 * width_px + 1))
    grown = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
    return grown & ~mask


def _edges(image):
    g = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy) / 4.0


def seam_score(raw, final, mask, width_px=3):
    """How visible the join around the kept area is: extra edge strength along the boundary in the final
    picture compared with the model's own picture (which has no join). 0 = invisible; visible halos measured 5-7, clean joins 1-2."""
    if not mask.any():
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width_px + 1, 2 * width_px + 1))
    m = mask.astype(np.uint8)
    band = (cv2.dilate(m, k) - cv2.erode(m, k)).astype(bool)
    if not band.any():
        return None
    extra = np.maximum(0.0, _edges(final) - _edges(raw))
    return round(float(extra[band].mean()), 2)


def summarise(original, raw, final, protect_mask=None, threshold=None):
    """Numbers for one edit.
    changed_pct      : share of the photo that changed in the final result
    protected_drift  : how much the model itself changed the protected area (before we copied it back), mean 0-255
    protected_final  : change left in the protected area after copy-back (should be ~0)
    seam_diff        : how visible the join around the protected area is (seam_score; high = visible edge)
    """
    t = settings.CHANGE_THRESHOLD if threshold is None else threshold
    d_final = diff_map(original, final)
    out = {"changed_pct": round(100.0 * float((d_final > t).mean()), 2)}
    if protect_mask is not None and protect_mask.any():
        d_raw = diff_map(original, raw)
        out["protected_pct_of_photo"] = round(100.0 * float(protect_mask.mean()), 2)
        out["protected_drift"] = round(float(d_raw[protect_mask].mean()), 2)
        out["protected_final"] = round(float(d_final[protect_mask].mean()), 2)
        out["seam_diff"] = seam_score(raw, final, protect_mask)
    else:
        out.update(protected_pct_of_photo=0.0, protected_drift=None, protected_final=None, seam_diff=None)
    return out
