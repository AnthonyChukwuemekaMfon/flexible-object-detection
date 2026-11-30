"""Drawing boxes and labels on a picture, with a stable colour for every object type."""
import colorsys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def color_for(class_id: int) -> tuple:
    """A pleasant, well-spread colour per class (golden-ratio hue steps)."""
    h = (class_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.68, 0.92)
    return int(r * 255), int(g * 255), int(b * 255)


def hex_for(class_id: int) -> str:
    return "#%02x%02x%02x" % color_for(class_id)


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def draw_detections(img: Image.Image, dets: list, labels: bool = True) -> Image.Image:
    out = img.copy()
    if any(det.mask is not None for det in dets):          # tint the object's own outline first
        arr = np.asarray(out).astype(np.float32)
        for det in dets:
            if det.mask is not None:
                c = np.array(color_for(det.class_id), np.float32)
                arr[det.mask] = arr[det.mask] * 0.62 + c * 0.38
        out = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(out, "RGBA")
    scale = max(out.size) / 900
    lw = max(2, round(3 * scale))
    font = _font(max(12, round(17 * scale)))
    for det in dets:
        c = color_for(det.class_id)
        x1, y1, x2, y2 = det.box
        d.rounded_rectangle((x1, y1, x2, y2), radius=max(3, lw * 2), outline=c + (255,), width=lw,
                            fill=None if det.mask is not None else c + (28,))
        if not labels:
            continue
        text = f"{det.label} {det.confidence:.0%}"
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        pad = max(4, round(5 * scale))
        tw, th = r - l + pad * 2, b - t + pad * 2
        ty = y1 - th if y1 - th >= 0 else y1
        tx = min(x1, max(0, out.size[0] - tw))
        d.rounded_rectangle((tx, ty, tx + tw, ty + th), radius=max(3, pad), fill=c + (235,))
        d.text((tx + pad - l, ty + pad - t), text, fill=(255, 255, 255, 255), font=font)
    return out
