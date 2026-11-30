from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision.detector import Detector, letterbox, load_image, nms, summarize
from vision.render import draw_detections

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def det():
    return Detector()


def test_has_80_coco_classes(det):
    assert len(det.names) == 80 and det.names[0] == "person" and det.names[5] == "bus"


def test_letterbox_is_square_and_keeps_ratio():
    arr, r, dx, dy = letterbox(Image.new("RGB", (1280, 640)))
    assert arr.shape == (1, 3, 640, 640) and r == 0.5 and dx == 0 and dy == 160


def test_nms_drops_duplicates_keeps_separate_boxes():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 300, 400, 400]], float)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.45) == [0, 2]


def test_bus_photo_finds_bus_and_several_people(det):
    dets = det.detect(load_image(SAMPLES / "bus.jpg"))
    counts = summarize(dets)
    assert counts.get("bus") == 1 and counts.get("person", 0) >= 3


def test_boxes_are_inside_the_picture(det):
    img = load_image(SAMPLES / "bus.jpg")
    for d in det.detect(img):
        x1, y1, x2, y2 = d.box
        assert 0 <= x1 < x2 <= img.size[0] and 0 <= y1 < y2 <= img.size[1]


def test_higher_confidence_gives_fewer_results_and_filter_works(det):
    img = load_image(SAMPLES / "bus.jpg")
    assert len(det.detect(img, conf=0.7)) <= len(det.detect(img, conf=0.2))
    only = det.detect(img, conf=0.25, classes=["bus"])
    assert only and {d.label for d in only} == {"bus"}


def test_blank_picture_gives_nothing_and_does_not_crash(det):
    assert det.detect(Image.new("RGB", (320, 200), (255, 255, 255))) == []


def test_drawing_keeps_size_and_changes_pixels(det):
    img = load_image(SAMPLES / "bus.jpg")
    out = draw_detections(img, det.detect(img))
    assert out.size == img.size and np.asarray(out).tobytes() != np.asarray(img).tobytes()


@pytest.fixture(scope="module")
def big():
    from vision.detector import MODELS_DIR
    return Detector(MODELS_DIR / "yoloe-pf.onnx")


def test_big_model_has_thousands_of_classes_including_everyday_products(big):
    names = set(big.names)
    assert len(names) > 4000
    for want in ("shoe", "bag", "backpack", "container", "portable battery", "charger", "smartphone", "bottle"):
        assert want in names, want


def test_big_model_finds_footwear_in_photos_and_gives_outlines(big):
    dets = big.detect(load_image(SAMPLES / "bus.jpg"), conf=0.3)
    labels = " ".join(d.label for d in dets)
    assert "shoe" in labels or "boot" in labels
    assert any(d.mask is not None and d.mask.shape == (1080, 810) and d.mask.any() for d in dets)
    cleats = big.detect(load_image(SAMPLES / "messi5.jpg"), conf=0.3)
    assert any(d.label in ("cleat", "shoe") for d in cleats)


def test_big_model_hides_scenery_unless_asked(big):
    img = load_image(SAMPLES / "bus.jpg")
    assert all("street" not in d.label for d in big.detect(img, conf=0.25))
    from vision.detector import is_scenery
    assert is_scenery("city street") and not is_scenery("city bus") and not is_scenery("shoe")


def test_everything_mode_has_the_everyday_vocabulary():
    from vision.detector import load_model
    m = load_model("everything")
    names = set(m.names)
    for want in ("power bank", "plastic container", "tupperware", "kettle", "headphones", "plantain", "man", "woman", "boy",
                 "girl", "baby", "child", "banana", "mango", "spoon", "fork", "backpack", "sneakers", "smartphone", "laptop"):
        assert want in names, want
    assert "person" in names     # from the 80-object model


def test_everything_mode_merges_models_and_keeps_boxes_clean():
    from vision.detector import load_model
    m = load_model("everything")
    counts = summarize(m.detect(load_image(SAMPLES / "messi5.jpg"), conf=0.3))
    assert counts.get("person", 0) + counts.get("boy", 0) + counts.get("man", 0) >= 3
    dets = m.detect(load_image(SAMPLES / "bus.jpg"), conf=0.3)
    assert any(d.label == "bus" for d in dets) and any("shoe" in d.label or "sneaker" in d.label for d in dets)
    assert all(0 <= d.class_id < m.nc for d in dets)
    assert m.detect(load_image(SAMPLES / "bus.jpg"), conf=0.3, classes=["bus"])[0].label == "bus"


def test_people_words_need_confidence_and_can_be_switched_off():
    from vision.detector import PEOPLE, load_model
    m = load_model("everything")
    img = load_image(SAMPLES / "bus.jpg")
    assert all(d.confidence >= 0.4 for d in m.detect(img, conf=0.2) if d.label in PEOPLE)
    assert not [d for d in m.detect(img, conf=0.2, people=False) if d.label in PEOPLE]


def test_a_person_box_is_replaced_by_a_more_specific_word_for_the_same_body():
    from vision.detector import Detection, Ensemble, _iou
    class Fake:
        has_masks = False
        def __init__(self, names, dets): self.names, self._d = names, dets
        def detect(self, *a, **k): return list(self._d)
    box = (10, 10, 100, 200)
    a = Fake(["woman"], [Detection("woman", 0, 0.6, box)])
    b = Fake(["person"], [Detection("person", 0, 0.9, (12, 12, 98, 198))])
    out = Ensemble([a, b]).detect(Image.new("RGB", (300, 300)), conf=0.3)
    assert [d.label for d in out] == ["woman"] and _iou(box, box) == 1.0
