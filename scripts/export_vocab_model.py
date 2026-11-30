"""Rebuilds models/yoloe-vocab.onnx from data/vocab.txt. Needs: pip install ultralytics clip-anytorch ftfy regex tqdm "setuptools<81"
and models/yoloe-11s-seg.pt (Ultralytics assets release). Edit data/vocab.txt first to add or remove words (run scripts/make_vocab.py to regenerate it)."""
from ultralytics import YOLOE
from pathlib import Path
names = [l.strip() for l in open("data/vocab.txt", encoding="utf-8") if l.strip()]
m = YOLOE("models/yoloe-11s-seg.pt")
m.set_classes(names, m.get_text_pe(names))
p = m.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
import shutil; shutil.copy(p, "models/yoloe-vocab.onnx"); print("EXPORTED", p, Path(p).stat().st_size/1e6)
