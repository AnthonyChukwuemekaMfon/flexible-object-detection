# 👁️ Sightline

Snap or upload a picture (or a short video) and see every object in it: named, counted and boxed.
Models (ONNX Runtime, CPU only, no PyTorch needed), three modes in the sidebar:
- **Everything** (default): **YOLOE-11s with our own 1,490-word everyday vocabulary** (`data/vocab.txt`: gadgets, utensils, fruit, bags, shoes, containers, clothes, furniture, power bank, tupperware, kettle, headphones, plantain... and man, woman, boy, girl, baby, child) merged with **YOLOv8n** (80 COCO objects, strong on people and common things).
- **Explore**: YOLOE prompt-free, a 4,585-word general list for rare things (odd names are common).
- **Everyday**: YOLOv8n alone, the fastest.
Each object gets an outline, a name and a confidence.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```
Open the Snap tab and allow the camera, or use Upload / Video.

## The notebook
`Sightline_Detection.ipynb` runs the main model: classes, how a picture becomes boxes (letterbox -> network -> threshold -> NMS),
sample results, the confidence-threshold effect, speed, an optional re-export from `models/yolov8n.pt` (needs `pip install ultralytics`),
and it writes `models/model_card.json`, which the app shows in the sidebar. Needs `pip install jupyter matplotlib`.

## Files
- `app.py` - the web app (Streamlit)
- `vision/detector.py` - letterbox, ONNX inference, non-max suppression
- `vision/render.py` - boxes, labels, colours
- `models/yoloe-vocab.onnx` (43 MB), `models/yoloe-pf.onnx` (48 MB), `models/yolov8n.onnx` (13 MB) - the models
- `data/vocab.txt` - the word list; `scripts/make_vocab.py` and `scripts/export_vocab_model.py` rebuild the model after you edit it (notebook section 7)
- `tests/` - `pytest -q tests`

## Deploy (Streamlit Community Cloud)
The model files are 43-48 MB, above GitHub's 25 MB limit for uploads in the browser, so push with the git command line (`git add . && git commit -m init && git push`), which allows files up to 100 MB. Then create the app at share.streamlit.io with main file `app.py`. No secrets needed.
Camera access works because the site is served over HTTPS. Free apps sleep when idle; the first visit wakes them.

## Limits
- **It is a general model, not tested on every item.** Power banks, plastic containers and similar are in the word list but were not tested on real photos of them (none were available while building). They may come out under a close name (portable charger, box, container) or be missed in clutter or poor light. Check it on your own photos.
- **Wrong labels happen**, especially on small things (a sign called a fire hydrant, a fruit called a bagel). Raise the confidence slider to cut them.
- **People words (man, woman, boy, girl, baby) are guesses from appearance**, the model is much less sure about them than about objects, so they are only shown at 40%+ certainty and can still be wrong. There is a switch to turn them off. Sightline never identifies who anyone is.
- Speed: about 0.5 s per picture in Everything mode on a modest CPU (0.1 s Everyday, 1 s Explore). A phone or old laptop may be slower.
- The word list is fixed per model file; to add words edit `data/vocab.txt` and rebuild (notebook section 7).
- Free Streamlit cloud has about 1 GB of memory; if Everything mode runs out there, make Everyday the default or use a larger host. Not tested on the cloud.
- No accuracy score is claimed for the word-list model; it was not re-measured here.
