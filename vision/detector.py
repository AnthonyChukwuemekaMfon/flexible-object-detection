"""YOLOv8n object detector running on ONNX Runtime (no PyTorch needed).

Pipeline: letterbox the picture to 640x640 -> network -> decode 8400 candidate boxes -> keep confident ones
-> non-max suppression (drop duplicate boxes on the same object) -> boxes in the original picture's pixels.
"""
import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "yolov8n.onnx"
SIZE = 640

# key -> (title, files, one-line description). Several files = results from each are merged.
MODELS = {
    "everything": ("Everything (gadgets, utensils, fruit, bags, shoes, people...)", ("yoloe-vocab.onnx", "yolov8n.onnx"),
                   "A 1,490-word everyday vocabulary (YOLOE) double-checked by YOLOv8n. Names men, women, boys, girls and babies too."),
    "explore": ("Explore (4,585 names, rare things)", ("yoloe-pf.onnx",),
                "YOLOE prompt-free: a huge general word list. Finds unusual things but also gives odd names."),
    "everyday": ("Everyday (80 objects, fastest)", ("yolov8n.onnx",),
                 "YOLOv8n trained on COCO: people, vehicles, animals and common household items."),
}
PEOPLE_MIN_CONF = 0.40     # man/woman/boy/girl guesses are weaker than object names, so they need more certainty
PEOPLE = {"man", "woman", "boy", "girl", "baby", "child", "toddler", "teenager", "adult", "newborn", "bride", "groom", "student"}

# The big vocabulary also contains scenery and descriptions (street, sky, hairstyle, emotion...) that are not objects.
# They are hidden by default so the results stay about things you could pick up or point at.
_SCENERY_LAST_WORD = {
    "street", "road", "sky", "cloud", "clouds", "crowd", "landscape", "scenery", "skyline", "pavement", "sidewalk",
    "ground", "floor", "wall", "background", "shadow", "reflection", "night", "nightview", "daytime", "sunset",
    "sunrise", "sunlight", "weather", "style", "pattern", "texture", "view", "scene", "horizon", "room", "interior",
    "exterior", "party", "event", "celebration", "forest", "park", "square", "hall", "factory",
}
_SCENERY_EXACT = {
    "actor", "actress", "child actor", "brunette", "blond", "blonde", "redhead", "selfie", "portrait", "smile",
    "tourist", "crowded", "city", "downtown", "suburb", "outdoor", "indoor", "emotion", "hairstyle", "haircut",
    "film producer", "composer", "cloudy", "autumn", "winter", "summer", "spring", "rain", "snow", "agriculture",
    "vacation", "tradition", "culture", "fashion",
}


def is_scenery(name: str) -> bool:
    n = name.lower().strip()
    return n in _SCENERY_EXACT or n.split()[-1] in _SCENERY_LAST_WORD


@dataclass
class Detection:
    label: str
    class_id: int
    confidence: float
    box: tuple          # (x1, y1, x2, y2) in pixels of the original picture
    mask: object = None  # optional boolean array (H, W) outlining the object itself

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def load_image(source) -> Image.Image:
    """Open a path / file object, fix phone rotation (EXIF) and return RGB."""
    img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def letterbox(img: Image.Image, size: int = SIZE):
    """Resize keeping the aspect ratio and pad to a square. Returns (CHW float array, scale, pad_x, pad_y)."""
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (dx, dy))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(arr), r, dx, dy


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list:
    """Greedy non-max suppression. boxes are (n, 4) xyxy. Returns kept indices, best first."""
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


class Detector:
    def __init__(self, path=MODEL_PATH):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"])
        self.names = [names[i] for i in range(len(names))]
        self.nc = len(self.names)
        self.has_masks = len(self.session.get_outputs()) > 1       # segmentation models also give an outline
        self.scenery_idx = np.array([i for i, n in enumerate(self.names) if is_scenery(n)], dtype=int)

    def raw(self, img: Image.Image):
        """Run the network only. Returns (candidates (8400, 4+classes[+32]), proto or None, scale, pad_x, pad_y)."""
        x, r, dx, dy = letterbox(img)
        outs = self.session.run(None, {self.input_name: x})
        proto = outs[1][0] if len(outs) > 1 else None
        return outs[0][0].T, proto, r, dx, dy

    def _masks(self, coefs, proto, boxes, size, r, dx, dy):
        """Turn mask coefficients into one boolean outline per detection, in the original picture's pixels."""
        W, H = size
        m = 1.0 / (1.0 + np.exp(-(coefs @ proto.reshape(proto.shape[0], -1))))          # (n, 160*160)
        out = []
        for k in range(len(m)):
            full = Image.fromarray(m[k].reshape(proto.shape[1:]).astype(np.float32), mode="F").resize((SIZE, SIZE), Image.BILINEAR)
            crop = full.crop((dx, dy, SIZE - dx, SIZE - dy)).resize((W, H), Image.BILINEAR)
            arr = np.asarray(crop) > 0.5
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[k]]
            keep = np.zeros_like(arr)
            keep[max(0, y1):y2, max(0, x1):x2] = True
            out.append(arr & keep)
        return out

    def detect(self, img: Image.Image, conf: float = 0.25, iou: float = 0.45, classes=None,
               max_det: int = 100, agnostic=None, masks: bool = True, scenery: bool = False) -> list:
        """Find objects. `classes` optionally limits to some names (or ids).
        `agnostic` (default: on for big vocabularies) makes overlapping boxes compete across names too, so one object gets one label."""
        out, proto, r, dx, dy = self.raw(img)
        scores_all = out[:, 4:4 + self.nc]
        if not scenery and len(self.scenery_idx):
            scores_all = scores_all.copy()
            scores_all[:, self.scenery_idx] = 0          # so the next best real object wins instead
        cls = scores_all.argmax(1)
        score = scores_all.max(1)
        keep = score >= conf
        if classes:
            wanted = {self.names.index(c) if isinstance(c, str) else int(c) for c in classes}
            keep &= np.isin(cls, list(wanted))
        out, cls, score = out[keep], cls[keep], score[keep]
        if not len(out):
            return []
        if agnostic is None:
            agnostic = self.nc > 200
        cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        shift = 0.0 if agnostic else cls[:, None] * 4096.0      # class-aware: push classes far apart so they never overlap
        idx = nms(boxes + shift, score, iou)[:max_det]
        W, H = img.size
        dets, final, used = [], [], []
        for i in idx:
            x1, y1, x2, y2 = boxes[i]
            x1, x2 = np.clip([(x1 - dx) / r, (x2 - dx) / r], 0, W)
            y1, y2 = np.clip([(y1 - dy) / r, (y2 - dy) / r], 0, H)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            final.append((float(x1), float(y1), float(x2), float(y2)))
            dets.append(Detection(self.names[cls[i]], int(cls[i]), float(score[i]), final[-1]))
            used.append(int(i))
        if masks and self.has_masks and proto is not None and dets:
            coefs = out[used][:, 4 + self.nc:4 + self.nc + proto.shape[0]]
            for d, m in zip(dets[:30], self._masks(coefs[:30], proto, final[:30], (W, H), r, dx, dy)):
                d.mask = m
        return dets


def _iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / u if u > 0 else 0.0


class Ensemble:
    """Runs several models on the same picture and merges the results into one clean list.

    A big-vocabulary model names many more things but can miss small or crowded everyday objects, which the 80-object model
    is good at. Where both see the same object the more confident one wins; where one says 'person' and another gives a more
    specific word (man, woman, boy, girl, baby...), the specific word wins."""

    def __init__(self, models: list):
        self.models = models
        self.names = []
        for m in models:
            self.names += [n for n in m.names if n not in set(self.names)]
        self._id = {n: i for i, n in enumerate(self.names)}
        self.nc = len(self.names)
        self.has_masks = any(m.has_masks for m in models)

    def detect(self, img: Image.Image, conf: float = 0.25, iou: float = 0.45, classes=None,
               max_det: int = 100, agnostic=None, masks: bool = True, scenery: bool = False, people: bool = True) -> list:
        found = []
        for model in self.models:
            want = None
            if classes:
                want = [c for c in classes if c in set(model.names)]
                if not want:
                    continue
            found += model.detect(img, conf=conf, iou=iou, classes=want, max_det=max_det, masks=masks, scenery=scenery)
        if not found:
            return []
        found = [d for d in found if d.label not in PEOPLE or (people and d.confidence >= max(conf, PEOPLE_MIN_CONF))]
        specific = [d for d in found if d.label in PEOPLE]
        found = [d for d in found if not (d.label == "person" and any(_iou(d.box, s.box) > 0.5 for s in specific))]
        order = sorted(range(len(found)), key=lambda i: -found[i].confidence)
        boxes = np.array([found[i].box for i in order], dtype=float)
        keep = nms(boxes, np.array([found[i].confidence for i in order]), max(iou, 0.5))[:max_det]
        out = []
        for k in keep:
            d = found[order[k]]
            d.class_id = self._id.get(d.label, 0)
            out.append(d)
        return out


def load_model(key: str, models_dir: Path = MODELS_DIR):
    """Build the detector for a mode from MODELS (a single model or an Ensemble). Missing files are skipped."""
    files = [f for f in MODELS[key][1] if (models_dir / f).exists()]
    if not files:
        raise FileNotFoundError(f"model file(s) for '{key}' not found in {models_dir}")
    dets = [Detector(models_dir / f) for f in files]
    return dets[0] if len(dets) == 1 else Ensemble(dets)


def summarize(dets: list) -> dict:
    """{'person': 4, 'bus': 1} sorted by count then name."""
    counts: dict = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
