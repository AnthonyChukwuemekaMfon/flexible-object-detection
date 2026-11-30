"""Sightline - snap or upload a picture and see every object in it, with names."""
import html
import io
import json
import tempfile
import time
from pathlib import Path

import streamlit as st

from vision.detector import MODELS, MODELS_DIR, load_image, load_model, summarize
from vision.render import draw_detections, hex_for

try:
    import cv2
except ImportError:                      # video tab is optional
    cv2 = None

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Sightline", page_icon="👁️", layout="wide")


def _major_minor(v: str):
    return tuple(int(p) for p in v.split(".")[:2] if p.isdigit())


# Newer Streamlit replaced use_container_width with width="stretch"; this works on both.
STRETCH = {"width": "stretch"} if _major_minor(st.__version__) >= (1, 50) else {"use_container_width": True}

EMOJI = {
    "person": "🧍", "bicycle": "🚲", "car": "🚗", "motorcycle": "🏍️", "airplane": "✈️", "bus": "🚌", "train": "🚆",
    "truck": "🚚", "boat": "⛵", "traffic light": "🚦", "bench": "🪑", "bird": "🐦", "cat": "🐱", "dog": "🐶",
    "horse": "🐴", "sheep": "🐑", "cow": "🐄", "elephant": "🐘", "bear": "🐻", "zebra": "🦓", "giraffe": "🦒",
    "backpack": "🎒", "umbrella": "☂️", "handbag": "👜", "tie": "👔", "suitcase": "🧳", "sports ball": "⚽",
    "kite": "🪁", "bottle": "🍼", "wine glass": "🍷", "cup": "☕", "fork": "🍴", "knife": "🔪", "spoon": "🥄",
    "bowl": "🥣", "banana": "🍌", "apple": "🍎", "sandwich": "🥪", "orange": "🍊", "broccoli": "🥦", "carrot": "🥕",
    "pizza": "🍕", "donut": "🍩", "cake": "🍰", "chair": "💺", "couch": "🛋️", "potted plant": "🪴", "bed": "🛏️",
    "dining table": "🍽️", "toilet": "🚽", "tv": "📺", "laptop": "💻", "mouse": "🖱️", "remote": "🎛️",
    "keyboard": "⌨️", "cell phone": "📱", "microwave": "♨️", "oven": "🔥", "refrigerator": "🧊", "book": "📚",
    "clock": "🕒", "vase": "🏺", "scissors": "✂️", "teddy bear": "🧸", "toothbrush": "🪥",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.stApp { background: linear-gradient(180deg, #eef4ff 0%, #ffffff 340px); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }
.hero { padding: 28px 32px; border-radius: 22px; color: #fff; margin-bottom: 18px;
  background: radial-gradient(1200px 300px at 90% -20%, rgba(255,255,255,.22), transparent 60%),
              linear-gradient(120deg, #1d4ed8 0%, #4f46e5 55%, #7c3aed 100%);
  box-shadow: 0 18px 40px -18px rgba(79,70,229,.55); }
.hero h1 { margin: 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -.02em; color: #fff; }
.hero p { margin: 6px 0 14px; font-size: 1.05rem; opacity: .92; }
.pill { display: inline-block; margin: 0 8px 6px 0; padding: 5px 12px; border-radius: 999px; font-size: .82rem;
  font-weight: 600; background: rgba(255,255,255,.17); border: 1px solid rgba(255,255,255,.28); }
.card { background: #fff; border: 1px solid #e6ecf7; border-radius: 18px; padding: 18px 20px;
  box-shadow: 0 10px 28px -20px rgba(30,58,138,.35); }
.big { font-size: 2.6rem; font-weight: 800; line-height: 1; color: #1e293b; letter-spacing: -.03em; }
.sub { color: #64748b; font-size: .9rem; margin-top: 4px; }
.chip { display: inline-flex; align-items: center; gap: 6px; margin: 4px 6px 0 0; padding: 6px 12px 6px 8px;
  border-radius: 999px; background: #f8fafc; border: 1px solid #e2e8f0; font-weight: 600; font-size: .92rem; color: #1e293b; }
.chip i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.chip b { color: #475569; font-weight: 700; }
.row { display: flex; align-items: center; gap: 10px; padding: 7px 0; border-bottom: 1px solid #f1f5f9; font-size: .92rem; }
.row:last-child { border-bottom: 0; }
.row .nm { flex: 0 0 38%; font-weight: 600; color: #1e293b; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.row .bar { flex: 1; height: 8px; background: #eef2f7; border-radius: 8px; overflow: hidden; }
.row .bar span { display: block; height: 100%; border-radius: 8px; }
.row .pc { flex: 0 0 44px; text-align: right; color: #475569; font-variant-numeric: tabular-nums; font-weight: 600; }
.empty { text-align: center; padding: 38px 10px; color: #64748b; }
.empty .ic { font-size: 2.6rem; }
.small { color: #94a3b8; font-size: .82rem; }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 700; font-size: 1rem; }
section[data-testid="stSidebar"] { background: #f8faff; border-right: 1px solid #e6ecf7; }
</style>
"""


def available_models() -> dict:
    return {k: v for k, v in MODELS.items() if any((MODELS_DIR / f).exists() for f in v[1])}


@st.cache_resource(show_spinner="Loading the vision model...")
def get_detector(key: str):
    return load_model(key)


def card_info() -> dict:
    p = ROOT / "models" / "model_card.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def esc(s) -> str:
    return html.escape(str(s))


def png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def results_panel(img, dets, ms: float, key: str, labels: bool = True):
    """Annotated picture on the left; names, counts and confidences on the right."""
    left, right = st.columns([1.55, 1], gap="large")
    shown = draw_detections(img, dets, labels=labels)
    with left:
        st.image(shown, **STRETCH)
        st.download_button("⬇️ Download annotated picture", png_bytes(shown), file_name="sightline.png",
                           mime="image/png", key=f"dl_{key}", **STRETCH)
    counts = summarize(dets)
    ids = {d.label: d.class_id for d in dets}
    with right:
        n = len(dets)
        if not n:
            st.markdown('<div class="card empty"><div class="ic">🔍</div><b>No objects found</b><br>'
                        'Try better light, move closer, or lower the confidence in the sidebar.</div>',
                        unsafe_allow_html=True)
            return
        kinds = len(counts)
        st.markdown(
            f'<div class="card"><div class="big">{n}</div>'
            f'<div class="sub">object{"s" if n != 1 else ""} found · {kinds} kind{"s" if kinds != 1 else ""} · {ms:.0f} ms</div>'
            + "".join(f'<span class="chip"><i style="background:{hex_for(ids[k])}"></i>{EMOJI.get(k, "")} {esc(k)} <b>×{v}</b></span>'
                      for k, v in counts.items()) + "</div>", unsafe_allow_html=True)
        rows = "".join(
            f'<div class="row"><span class="nm">{EMOJI.get(d.label, "•")} {esc(d.label)}</span>'
            f'<span class="bar"><span style="width:{d.confidence * 100:.0f}%;background:{hex_for(d.class_id)}"></span></span>'
            f'<span class="pc">{d.confidence:.0%}</span></div>'
            for d in sorted(dets, key=lambda d: -d.confidence)[:40])
        st.markdown(f'<div class="card" style="margin-top:14px"><b>Every object, most sure first</b>'
                    f'<div style="margin-top:8px">{rows}</div></div>', unsafe_allow_html=True)


def run(det, img, settings):
    t = time.perf_counter()
    extra = {"people": settings["people"]} if hasattr(det, "models") else {}
    dets = det.detect(img, conf=settings["conf"], iou=settings["iou"], classes=settings["classes"],
                      scenery=settings["scenery"], **extra)
    return dets, (time.perf_counter() - t) * 1000


def empty_state(icon: str, title: str, text: str):
    st.markdown(f'<div class="card empty"><div class="ic">{icon}</div><b>{title}</b><br>{text}</div>',
                unsafe_allow_html=True)


def tab_snap(det, settings):
    st.markdown("##### Point your camera at things and take a picture")
    shot = st.camera_input("Camera", label_visibility="collapsed")
    if shot is None:
        empty_state("📸", "Take a picture to begin",
                    "Put one or more objects in view (a phone, a cup, a bottle, a chair...) and press <b>Take Photo</b>.")
        return
    img = load_image(shot)
    dets, ms = run(det, img, settings)
    results_panel(img, dets, ms, "snap", settings["labels"])


def tab_upload(det, settings):
    st.markdown("##### Upload one or more pictures")
    files = st.file_uploader("Pictures", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True,
                             label_visibility="collapsed")
    if not files:
        empty_state("🖼️", "Drop pictures here", "JPG, PNG or WebP. You can add several at once.")
        return
    for i, f in enumerate(files[:8]):
        st.markdown(f"**{esc(f.name)}**")
        img = load_image(f)
        dets, ms = run(det, img, settings)
        results_panel(img, dets, ms, f"up{i}", settings["labels"])
        st.markdown("<hr style='border:0;border-top:1px solid #e6ecf7;margin:18px 0'>", unsafe_allow_html=True)
    if len(files) > 8:
        st.info("Showing the first 8 pictures.")


def tab_video(det, settings):
    st.markdown("##### Upload a short video")
    if cv2 is None:
        st.warning("Video needs OpenCV: `pip install opencv-python-headless`.")
        return
    f = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv", "webm"], label_visibility="collapsed")
    every = st.slider("Check one frame every (seconds)", 0.5, 5.0, 1.0, 0.5)
    if f is None:
        empty_state("🎞️", "Drop a short video", "Sightline checks a frame every second or so and tells you what appeared.")
        return
    with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
        tmp.write(f.getbuffer())
        path = tmp.name
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * every)))
    frames = list(range(0, total, step))[:30]
    if not frames:
        st.error("I could not read frames from that video.")
        return
    best: dict = {}
    gallery = []
    bar = st.progress(0.0, text="Looking through the video...")
    for n, idx in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            continue
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        dets, _ = run(det, img, settings)
        for k, v in summarize(dets).items():
            best[k] = max(best.get(k, 0), v)
        gallery.append((idx / fps, draw_detections(img, dets, settings["labels"]), len(dets)))
        bar.progress((n + 1) / len(frames), text=f"Frame {n + 1} of {len(frames)}")
    cap.release()
    Path(path).unlink(missing_ok=True)
    bar.empty()
    if not best:
        st.info("No objects found in the checked frames.")
    else:
        ids = {n: i for i, n in enumerate(det.names)}
        st.markdown('<div class="card"><b>Seen in this video</b> <span class="small">(most at once in one frame)</span><br>'
                    + "".join(f'<span class="chip"><i style="background:{hex_for(ids[k])}"></i>{EMOJI.get(k, "")} {esc(k)} <b>×{v}</b></span>'
                              for k, v in sorted(best.items(), key=lambda kv: -kv[1])) + "</div>", unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    cols = st.columns(3)
    for i, (sec, im, n) in enumerate(gallery):
        with cols[i % 3]:
            st.image(im, caption=f"{sec:.1f}s · {n} object{'s' if n != 1 else ''}", **STRETCH)


def sidebar():
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        models = available_models()
        keys = list(models)
        key = st.selectbox("What should I look for?", keys, format_func=lambda k: models[k][0],
                           help="Everything finds far more kinds of objects but is slower. Everyday is quick and covers common things.")
        st.markdown(f"<span class='small'>{esc(models[key][2])}</span>", unsafe_allow_html=True)
        det = get_detector(key)
        conf = st.slider("How sure should I be?", 0.10, 0.90, 0.30, 0.05,
                         help="Higher = fewer, more certain results. Lower = finds more, but may guess wrong.")
        iou = st.slider("Merge overlapping boxes", 0.20, 0.90, 0.50, 0.05,
                        help="Higher keeps more boxes that overlap each other.")
        picks = st.multiselect("Only look for", det.names, placeholder=f"Everything ({len(det.names):,} kinds)")
        labels = st.toggle("Show names on the picture", value=True)
        people = st.toggle("Name people (man, woman, boy, girl, baby)", value=True,
                           help="These are guesses from how someone looks, and can be wrong. Turn off to just say 'person'. "
                                "Sightline never identifies who anyone is.") if hasattr(det, "models") else True
        scenery = st.toggle("Include scenery and descriptions", value=False,
                            help="Street, sky, room, hairstyle... things that are not objects. Off keeps results about objects.") \
            if det.nc > 2000 else False
        st.markdown("---")
        info = card_info().get("models", {}).get(key, {})
        st.markdown("### 🧠 About the model")
        st.markdown(
            f"**{esc(models[key][0])}**<br>"
            f"<span class='small'>Recognises {det.nc:,} kinds of objects. Runs on a normal CPU"
            + (f"; about {info['median_ms']} ms per picture on the machine that built it" if info.get("median_ms") else "")
            + ".</span>", unsafe_allow_html=True)
        with st.expander("What can it recognise?"):
            q = st.text_input("Search the list", placeholder="e.g. shoe, battery, bag", key="vocab_q")
            hits = [n for n in det.names if q.strip().lower() in n.lower()] if q.strip() else det.names[:60]
            st.write(", ".join(hits[:200]) + (" ..." if len(hits) > 200 else "") if hits else "Nothing like that in the list.")
        st.markdown("<span class='small'>Pictures are processed in memory and not stored.</span>", unsafe_allow_html=True)
    return det, {"conf": conf, "iou": iou, "classes": picks or None, "labels": labels, "scenery": scenery, "people": people}


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    if not available_models():
        st.error("No model file found in the models/ folder.")
        st.stop()
    try:
        det, settings = sidebar()
    except Exception as e:                       # corrupt model file
        st.error(f"The vision model could not be loaded: {e}")
        st.stop()
    st.markdown('<div class="hero"><h1>👁️ Sightline</h1>'
                '<p>Snap a picture and see every object in it: gadgets, utensils, fruit, bags, shoes and thousands more, named and counted.</p>'
                '<span class="pill">Gadgets, utensils, fruit, bags, shoes</span><span class="pill">People: man, woman, child, baby</span><span class="pill">Many at once</span>'
                '<span class="pill">Camera, photos &amp; video</span></div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["📸  Snap", "🖼️  Upload", "🎞️  Video"])
    with t1:
        tab_snap(det, settings)
    with t2:
        tab_upload(det, settings)
    with t3:
        tab_video(det, settings)


main()
