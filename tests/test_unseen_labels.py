"""The unseen_labels check, with made-up detections instead of a detector."""
import sys
import types

import numpy as np
import pytest
from PIL import Image

from dsgate.core import load
from dsgate.inject import inject
from dsgate.model_checks import check_class_agreement, check_unseen_labels

SPOTS = [(0.15 + 0.14 * i, 0.3) for i in range(6)]


def build(root, photos, names=("cow", "goat")):
    """photos: {name: class id}; six boxes each, all in one row."""
    for d in ("images/train", "labels/train"):
        (root / d).mkdir(parents=True)
    (root / "data.yaml").write_text(f"names: [{', '.join(names)}]")
    for stem, cls in photos.items():
        Image.new("RGB", (64, 64)).save(root / "images/train" / f"{stem}.jpg")
        (root / "labels/train" / f"{stem}.txt").write_text("\n".join(f"{cls} {x:.3f} {y} 0.08 0.08" for x, y in SPOTS))
    return load(root)


def found(n, conf=0.6, cls=0):
    xy = np.array([[x - .04, y - .04, x + .04, y + .04] for x, y in SPOTS[:n]]).reshape(-1, 4)
    return xy, np.full(n, conf), np.full(n, cls, int)


def run(ds, seen, monkeypatch, check=check_unseen_labels, **opts):
    monkeypatch.setitem(sys.modules, "ultralytics", types.ModuleType("ultralytics"))
    return check(ds, {"model": "x.pt", "_preds": {("train", k): v for k, v in seen.items()},
                      "_model_names": {0: "cow", 1: "goat"}, **opts})


def test_flags_the_photo_the_model_does_not_react_to(tmp_path, monkeypatch):
    ds = build(tmp_path, {f"p{i}": 0 for i in range(5)})
    r = run(ds, {**{f"p{i}": found(6) for i in range(4)}, "p4": found(1)}, monkeypatch)
    assert r.status == "WARN" and [f["photo"] for f in r.details["flagged"]] == ["p4"]
    assert (r.details["flagged"][0]["seen"], r.details["flagged"][0]["labels"]) == (1, 6)


def test_weak_or_wrong_class_reactions_count_as_seen(tmp_path, monkeypatch):
    ds = build(tmp_path, {f"p{i}": 0 for i in range(3)})
    r = run(ds, {"p0": found(6), "p1": found(6, conf=0.06), "p2": found(6, cls=1)}, monkeypatch)
    assert r.status == "PASS"


def test_a_class_the_model_never_finds_is_not_judged(tmp_path, monkeypatch):
    ds = build(tmp_path, {"p0": 0, "p1": 0, "p2": 1, "p3": 1})
    r = run(ds, {"p0": found(6), "p1": found(6), "p2": found(0), "p3": found(0)}, monkeypatch)
    assert r.status == "PASS" and {f["photo"] for f in r.details["not_judged"]} == {"p2", "p3"}


def test_skips_without_a_detector(tmp_path):
    assert check_unseen_labels(build(tmp_path, {"p0": 0}), {}).status == "SKIP"


@pytest.mark.parametrize("conf,matched", [(0.1, 0), (0.6, 6)])
def test_class_agreement_ignores_weak_detections(tmp_path, monkeypatch, conf, matched):
    ds = build(tmp_path, {"p0": 0})
    r = run(ds, {"p0": found(6, conf=conf)}, monkeypatch, check_class_agreement)
    assert sum(sum(v.values()) for v in r.details["confusion (rows=label, cols=model)"].values()) == matched


def test_moved_labels_land_off_the_objects(tmp_path):
    ds = build(tmp_path, {f"p{i}": 0 for i in range(3)})
    before = {t.stem: open(t.label).read() for t in ds.tiles.itertuples()}
    (tmp_path / "images/test").mkdir()
    fault, = inject(tmp_path, only={"moved_labels"})
    now = load(tmp_path)
    changed = [t.stem for t in now.tiles.itertuples() if open(t.label).read() != before[t.stem]]
    assert changed == [fault["item"]] and (now.boxes[now.boxes.stem == fault["item"]].cy > 0.5).all()


def test_an_unreadable_image_does_not_stop_the_detector(tmp_path, monkeypatch):
    ds = build(tmp_path, {"p0": 0, "p1": 0})

    class Arr(np.ndarray):
        def cpu(self): return self
        def numpy(self): return np.asarray(self)

    class YOLO:
        names, overrides = {0: "cow", 1: "goat"}, {"imgsz": 320}
        def __init__(self, path): pass
        def predict(self, image, imgsz=None, **kw):
            assert imgsz == 320                                  # the detector's own training size
            if "p1" in image:
                return []
            xy, cf, cl = (a.view(Arr) for a in found(6))
            return [types.SimpleNamespace(boxes=types.SimpleNamespace(xyxyn=xy, conf=cf, cls=cl))]
    mod = types.ModuleType("ultralytics")
    mod.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    r = check_unseen_labels(ds, {"model": "x.pt"})
    assert not r.details["flagged"]                              # one photo can't be compared with itself


def test_splits_are_not_compared_with_each_other(tmp_path, monkeypatch):
    ds = build(tmp_path, {f"p{i}": 0 for i in range(4)})
    val = ds.tiles.stem.isin(["p2", "p3"])                       # weak on val as a whole: not these photos' fault
    ds.tiles.loc[val, "split"] = "val"
    ds.boxes.loc[ds.boxes.stem.isin(["p2", "p3"]), "split"] = "val"
    monkeypatch.setitem(sys.modules, "ultralytics", types.ModuleType("ultralytics"))
    r = check_unseen_labels(ds, {"model": "x.pt", "_model_names": {}, "_preds": {
        ("train", "p0"): found(6), ("train", "p1"): found(6), ("val", "p2"): found(1), ("val", "p3"): found(1)}})
    assert r.status == "PASS" and len(r.details["not_judged"]) == 2
