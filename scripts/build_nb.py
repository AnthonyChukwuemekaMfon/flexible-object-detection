import nbformat as nbf
nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

M("""# Sightline: the object-detection models

Sightline names **many kinds of everyday things**: gadgets, utensils, fruit, bags, shoes, containers, clothes, furniture, and people (man, woman, boy, girl, baby). Everything runs with ONNX Runtime on an ordinary CPU (no GPU, no PyTorch).

| Mode | Model(s) | Knows |
|---|---|---|
| **Everything** (default) | **YOLOE-11s with our own word list** + YOLOv8n | 1,490 everyday words + the 80 COCO objects |
| **Explore** | YOLOE-11s prompt-free | 4,585 general words (rare things, odd names) |
| **Everyday** | YOLOv8n | 80 COCO objects, fastest |

The "own word list" model is the main one: YOLOE lets you give it a list of words, and it learns to find those. We built the list in `data/vocab.txt` (LVIS + Objects365 + our own: power bank, plastic container, tupperware, kettle, headphones, plantain, man, woman, baby...).

**This notebook** loads the models, checks the vocabulary, explains how a picture becomes boxes, runs the main mode on sample photos, shows the effect of the settings, measures speed, and saves a model card for the app.""")

C("""import json, sys, time, statistics
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "vision").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from vision.detector import MODELS, MODELS_DIR, PEOPLE, load_image, load_model, summarize, letterbox
from vision.render import draw_detections

everything, explore, everyday = load_model("everything"), load_model("explore"), load_model("everyday")
vocab_model = everything.models[0]
for key, d in (("everything", everything), ("explore", explore), ("everyday", everyday)):
    mb = sum((MODELS_DIR / f).stat().st_size for f in MODELS[key][1]) / 1e6
    print(f"{key:11s} {d.nc:5,d} names   {mb:5.1f} MB   files: {', '.join(MODELS[key][1])}")""")

M("## 1. Does it know the things I care about?")
C("""groups = {
  "people":     ["man", "woman", "boy", "girl", "baby", "child", "toddler", "teenager"],
  "fruit":      ["apple", "banana", "orange", "mango", "pineapple", "watermelon", "plantain", "guava", "pawpaw", "coconut", "avocado"],
  "gadgets":    ["smartphone", "laptop", "tablet", "headphones", "earbuds", "smartwatch", "power bank", "charger", "usb cable", "router", "camera", "speaker", "remote control", "computer mouse"],
  "utensils":   ["spoon", "fork", "knife", "plate", "bowl", "mug", "kettle", "frying pan", "cooking pot", "spatula", "water bottle", "lunch box"],
  "containers": ["plastic container", "tupperware", "food container", "plastic bucket", "jar", "carton box", "plastic bag"],
  "bags/shoes": ["backpack", "handbag", "school bag", "wallet", "suitcase", "sneakers", "sandals", "slippers", "boots", "high heels"],
}
names = set(everything.names)
for g, words in groups.items():
    print(f"{g:11s} known: {[w for w in words if w in names]}")
    miss = [w for w in words if w not in names]
    if miss: print(f"{'':11s} missing: {miss}")""")

M("""## 2. How one picture becomes a list of objects

1. **Letterbox** - shrink to fit 640x640 without squashing, pad the rest with grey.
2. **Network** - returns 8,400 candidate boxes. Each has 4 box numbers, one score per word, and 32 numbers that describe the object's outline.
3. **Threshold** - keep a candidate only if its best score is at least the confidence setting.
4. **Non-max suppression (NMS)** - many candidates sit on the same object. Keep the best, drop the overlapping ones.
5. **Outline** - combine the 32 numbers with the mask prototypes to draw each object's shape.
6. **Merge models** - in Everything mode the vocabulary model and YOLOv8n both run; one box is kept per object. If one says "person" and the other says "woman" (and is at least 40% sure), the more specific word wins.
7. **Un-letterbox** - map the boxes back to the original picture's pixels.""")
C("""img = load_image(ROOT / "samples" / "bus.jpg")
x, scale, pad_x, pad_y = letterbox(img)
out, proto, *_ = vocab_model.raw(img)
print("Original picture      :", img.size)
print("Network input         :", x.shape)
print("Network output        :", out.shape, "= 8400 candidates x (4 box + %d words + 32 outline numbers)" % vocab_model.nc)
print("Candidates >= 30%     :", int((out[:, 4:4 + vocab_model.nc].max(1) >= 0.30).sum()))
print("After NMS (one model) :", len(vocab_model.detect(img, conf=0.30)))
print("After merging models  :", len(everything.detect(img, conf=0.30)))""")

M("## 3. The main mode on sample photos")
C("""names = ["bus.jpg", "fruits.jpg", "messi5.jpg", "lena.jpg"]
fig, axes = plt.subplots(1, len(names), figsize=(18, 6))
for ax, n in zip(axes, names):
    im = load_image(ROOT / "samples" / n)
    dets = everything.detect(im, conf=0.30)
    ax.imshow(draw_detections(im, dets)); ax.axis("off")
    ax.set_title(n + "\\n" + (", ".join(f"{v} {k}" for k, v in summarize(dets).items()) or "nothing found"), fontsize=8)
plt.tight_layout(); plt.show()""")
C("""# Each model alone vs merged
for n in ["bus.jpg", "messi5.jpg"]:
    im = load_image(ROOT / "samples" / n)
    print(n)
    print("  vocabulary model :", summarize(vocab_model.detect(im, conf=0.30, masks=False)))
    print("  80-object model  :", summarize(everyday.detect(im, conf=0.30)))
    print("  merged           :", summarize(everything.detect(im, conf=0.30, masks=False)))
    print("  explore (4,585)  :", summarize(explore.detect(im, conf=0.30, masks=False)))""")

M("""## 4. People words

`man, woman, boy, girl, baby, child` are guesses from appearance. The model is much less sure about these than about objects, so a people word is only used when it is **at least 40% sure**; otherwise the box just says *person*. They can still be wrong, and the app has a switch to turn them off. Sightline never identifies who anyone is.""")
C("""img = load_image(ROOT / "samples" / "bus.jpg")
for people in (True, False):
    print("people words", "on " if people else "off", ":", summarize(everything.detect(img, conf=0.30, masks=False, people=people)))
print("raw scores :", [(d.label, round(d.confidence, 2)) for d in everything.detect(img, conf=0.15, masks=False, people=True) if d.label in PEOPLE or d.label == "person"])""")

M("""## 5. Confidence

A low threshold finds more objects but adds false alarms; a high one is cleaner but misses things.""")
C("""img = load_image(ROOT / "samples" / "bus.jpg")
levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
counts = [len(everything.detect(img, conf=c, masks=False)) for c in levels]
plt.figure(figsize=(7, 3.5)); plt.plot(levels, counts, marker="o", color="#4f46e5")
plt.xlabel("Confidence threshold"); plt.ylabel("Objects kept"); plt.title("Objects found in bus.jpg"); plt.grid(alpha=.3); plt.show()
print(dict(zip(levels, counts)))""")

M("## 6. Speed on this machine")
C("""def bench(d, runs=8, **kw):
    img = load_image(ROOT / "samples" / "bus.jpg")
    for _ in range(2): d.detect(img, **kw)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); d.detect(img, **kw); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)
ms = {k: bench(d, conf=0.3) for k, d in (("everything", everything), ("explore", explore), ("everyday", everyday))}
print({k: f"{v:.0f} ms" for k, v in ms.items()}, "(median per picture)")""")

M("""## 7. Changing the word list

Everything mode uses `data/vocab.txt`. To add or remove words, edit that file, then rebuild the model:

```
pip install ultralytics clip-anytorch ftfy regex tqdm "setuptools<81"
python scripts/make_vocab.py          # optional: regenerate the list (edit EXTRA inside first)
python scripts/export_vocab_model.py  # needs models/yoloe-11s-seg.pt from the Ultralytics assets release
```
That writes a new `models/yoloe-vocab.onnx`; the app picks it up with no code change. Adding a word makes the model *try* to find it, but a word the model has never seen visually may be found poorly. For best results on a specific item, check it on real photos.""")

M("## 8. Save the model card for the web app")
C("""card = {"models": {k: {"classes": d.nc, "median_ms": round(ms[k])} for k, d in (("everything", everything), ("explore", explore), ("everyday", everyday))},
        "sample_results": {n: summarize(everything.detect(load_image(ROOT / "samples" / n), conf=0.30)) for n in ["bus.jpg", "fruits.jpg", "messi5.jpg", "lena.jpg"]}}
(ROOT / "models" / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
print(json.dumps(card, indent=2))""")

M("""## Notes and limits
- No accuracy score is reported for the word-list model: it was not re-measured here. Check it on your own photos of the things you care about.
- A power bank, plastic container or similar may come out under a close name (portable charger, box, container) or be missed in clutter or poor light.
- The sample photos here are general ones; none shows a power bank or tupperware, so those words are known to the model but untested.""")

nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "Sightline_Detection.ipynb")
