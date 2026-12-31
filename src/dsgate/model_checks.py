"""Checks that need a trusted detector (optional: pip install dsgate[detector], pass --model).

The model is a second opinion, never the judge: it flags things for a person to look at.
  missing_labels   label-less tiles where the model sees a herd / a very confident animal, and
                   labelled tiles with confident detections no label covers (missed animals);
  class_agreement  for every labelled box, what class does the model call it? A class whose boxes the
                   model mostly calls one OTHER class points at a swapped id->name map (the Kenya bug);
  unseen_labels    photos where the model reacts to almost none of the labels, although it finds the same
                   classes elsewhere: the boxes may sit on nothing, or belong to another photo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .core import Dataset, Result


def _predict(ds: Dataset, opts: dict):
    """Run the detector once per image and cache {(split, stem): (xyxy_norm, conf, cls)} in opts.
    Kept down to `seen_conf` (weak reactions, for unseen_labels); the other checks apply their own higher floor."""
    if "_preds" in opts:
        return opts["_preds"]
    from ultralytics import YOLO
    model = YOLO(opts["model"])
    size = int(opts.get("imgsz") or model.overrides.get("imgsz") or 1280)       # the size it was trained at
    preds, unread = {}, set()
    for t in ds.tiles.itertuples():
        found = model.predict(t.image, conf=min(float(opts.get("pred_conf", 0.25)), float(opts.get("seen_conf", 0.05))), imgsz=size,
                          verbose=False, device=opts.get("device", "cpu"))
        if not found:                                            # won't decode: the images check reports it
            preds[(t.split, t.stem)] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
            unread.add((t.split, t.stem))
            continue
        r = found[0]
        preds[(t.split, t.stem)] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                    r.boxes.cls.cpu().numpy().astype(int))
    opts["_preds"], opts["_unread"] = preds, unread
    opts["_model_names"] = model.names
    return preds


def _ready(name: str, opts: dict) -> Result | None:
    if not opts.get("model"):
        return Result(name, "SKIP", "no --model given — needs a trusted detector")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return Result(name, "SKIP", "ultralytics not installed (pip install dsgate[detector])")
    return None


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (n,4) and b (m,4), xyxy."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _labels_xyxy(ds: Dataset):
    v = ds.boxes[ds.boxes.parse_ok & (ds.boxes.cls >= 0) & (ds.boxes.cls < len(ds.names))]
    out = {}
    for (s, t), g in v.groupby(["split", "stem"]):
        out[(s, t)] = (np.stack([(g.cx - g.w / 2).to_numpy(), (g.cy - g.h / 2).to_numpy(),
                                 (g.cx + g.w / 2).to_numpy(), (g.cy + g.h / 2).to_numpy()], 1), g.cls.to_numpy())
    return out


def check_missing_labels(ds: Dataset, opts: dict) -> Result:
    if (r := _ready("missing_labels", opts)) is not None:
        return r
    preds, labels = _predict(ds, opts), _labels_xyxy(ds)
    conf, herd, hi = float(opts.get("conf", 0.4)), int(opts.get("herd", 3)), float(opts.get("hi_conf", 0.7))
    flagged = []
    for t in ds.tiles.itertuples():
        xy, cf, _ = preds[(t.split, t.stem)]
        keep = cf >= conf
        xy, cf = xy[keep], cf[keep]
        if (t.split, t.stem) in labels:                       # labelled tile: confident boxes no label covers
            lxy = labels[(t.split, t.stem)][0]
            if len(xy):
                unc = (_iou(xy, lxy).max(1) < 0.1) if len(lxy) else np.ones(len(xy), bool)
                if (cf[unc] >= hi).sum() >= 2:
                    flagged.append({"split": t.split, "stem": t.stem, "kind": "uncovered", "n": int(unc.sum()),
                                    "max_conf": round(float(cf[unc].max()), 3), "image": t.image, "xy": xy[unc]})
        elif len(cf) >= herd or (len(cf) and cf.max() >= hi):    # empty tile with animal-like detections
            flagged.append({"split": t.split, "stem": t.stem, "kind": "empty", "n": int(len(cf)),
                            "max_conf": round(float(cf.max()), 3), "image": t.image, "xy": xy})
    arts = []
    if flagged:
        C = 200
        top = sorted(flagged, key=lambda f: (-f["n"], -f["max_conf"]))[:24]
        sheet = Image.new("RGB", (6 * C, ((len(top) + 5) // 6) * (C + 14)), "white")
        d = ImageDraw.Draw(sheet)
        for i, f in enumerate(top):
            with Image.open(f["image"]) as im0:
                im = im0.convert("RGB")
            W, H = im.size
            dr = ImageDraw.Draw(im)
            for x1, y1, x2, y2 in f["xy"]:
                dr.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=(255, 40, 40), width=4)
            r_, c_ = divmod(i, 6)
            sheet.paste(im.resize((C, C)), (c_ * C, r_ * (C + 14) + 14))
            d.text((c_ * C + 2, r_ * (C + 14) + 1), f"{f['kind']} {f['split']} n={f['n']} {f['max_conf']}", fill="black")
        Path(opts["out_dir"]).mkdir(parents=True, exist_ok=True)
        p = Path(opts["out_dir"]) / "missing_labels_sheet.jpg"
        sheet.save(p, quality=88)
        arts.append(str(p))
    n_empty = sum(f["kind"] == "empty" for f in flagged)
    return Result("missing_labels", "WARN" if flagged else "PASS",
                  f"{n_empty} label-less tiles look like they hold animals, {len(flagged) - n_empty} labelled tiles "
                  f"have >=2 confident detections no label covers — likely missed animals (a model trained on them "
                  f"learns 'animal = background')",
                  {"flagged": [{k: f[k] for k in ("split", "stem", "kind", "n", "max_conf")} for f in flagged[:60]]}, arts)


def check_class_agreement(ds: Dataset, opts: dict) -> Result:
    if (r := _ready("class_agreement", opts)) is not None:
        return r
    preds, labels = _predict(ds, opts), _labels_xyxy(ds)
    mnames = opts["_model_names"]
    # map model class ids to dataset class ids by name (case-insensitive); unmatched -> -1
    lookup = {n.lower(): i for i, n in enumerate(ds.names)}
    m2d = {k: lookup.get(str(v).lower(), -1) for k, v in mnames.items()}
    conf = np.zeros((len(ds.names), len(ds.names)), int)
    for key, (lxy, lcls) in labels.items():
        xy, cf, pc = preds[key]
        keep = cf >= float(opts.get("pred_conf", 0.25))
        xy, pc = xy[keep], pc[keep]
        if not len(xy) or not len(lxy):
            continue
        iou = _iou(lxy, xy)
        for i in range(len(lxy)):
            j = int(iou[i].argmax())
            if iou[i, j] >= 0.3 and m2d.get(int(pc[j]), -1) >= 0:
                conf[int(lcls[i]), m2d[int(pc[j])]] += 1
    issues = []
    for c in range(len(ds.names)):
        row, n = conf[c], conf[c].sum()
        if n < int(opts.get("min_matched", 10)):
            continue
        other = row.copy()
        other[c] = 0
        j = int(other.argmax())
        if other[j] / n >= float(opts.get("swap_share", 0.4)) and other[j] > row[c]:
            issues.append(f"'{ds.names[c]}' labels: the model calls {other[j]}/{n} of them '{ds.names[j]}' "
                          f"(and only {row[c]} '{ds.names[c]}')")
    agree = np.trace(conf) / max(conf.sum(), 1)
    return Result("class_agreement", "FAIL" if issues else "PASS",
                  (f"{len(issues)} classes whose labels the model mostly names as another class — check the "
                   f"id->name map: " + "; ".join(issues)) if issues else
                  f"labels and model agree on class for {agree:.0%} of matched boxes; no class looks swapped",
                  {"confusion (rows=label, cols=model)": {ds.names[i]: {ds.names[j]: int(conf[i, j])
                   for j in range(len(ds.names)) if conf[i, j]} for i in range(len(ds.names)) if conf[i].sum()},
                   "issues": issues})


def check_unseen_labels(ds: Dataset, opts: dict) -> Result:
    """Per source photo: the share of labels with any detection (even a weak one, of any class) centred inside them,
    against what the model manages on the same classes in the OTHER photos of that split (a detector does better on
    photos it was trained on, so splits are never mixed). Always a WARN, never a FAIL: a hard
    photo (haze, shade, unusual height) looks the same as a mislabelled one, so a person has to look."""
    if (r := _ready("unseen_labels", opts)) is not None:
        return r
    if ds.folders:
        return Result("unseen_labels", "SKIP", "needs boxes or outlines, not class folders")
    preds, labels = _predict(ds, opts), _labels_xyxy(ds)
    floor, min_n = float(opts.get("seen_conf", 0.05)), int(opts.get("unseen_min_labels", 5))
    low, usual = float(opts.get("unseen_share", 0.2)), float(opts.get("unseen_expected", 0.5))
    nc = len(ds.names)
    photos: dict = {}                                            # (split, photo) -> [labels, seen] per class
    for t in ds.tiles.itertuples():
        if (t.split, t.stem) not in labels or (t.split, t.stem) in opts.get("_unread", ()):
            continue
        lxy, lcls = labels[(t.split, t.stem)]
        xy, cf, _ = preds[(t.split, t.stem)]
        xy = xy[cf >= floor]
        cx, cy = (xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2
        seen = ((cx >= lxy[:, None, 0]) & (cx <= lxy[:, None, 2]) & (cy >= lxy[:, None, 1])
                & (cy <= lxy[:, None, 3])).any(1)
        c = photos.setdefault((t.split, t.frame if isinstance(t.frame, str) else t.stem), np.zeros((2, nc), int))
        np.add.at(c[0], lcls, 1)
        np.add.at(c[1], lcls, seen)
    total = {s: sum((c for (s2, _), c in photos.items() if s2 == s), np.zeros((2, nc), int)) for s in ds.splits}
    flagged, unjudged = [], []
    for (split, photo), c in photos.items():
        n = int(c[0].sum())
        if n < min_n:
            continue
        rest = total[split] - c                                         # leave this photo out of its own yardstick
        expected = float((c[0] * rest[1] / np.maximum(rest[0], 1)).sum() / n)
        share = float(c[1].sum() / n)
        row = {"split": split, "photo": photo, "labels": n, "seen": int(c[1].sum()), "usually_seen": round(expected, 2),
               "classes": [ds.names[i] for i in np.flatnonzero(c[0])]}
        if expected < usual:
            unjudged.append(row)                                 # weak on these classes, or no other photo has them
        elif share <= low:
            flagged.append(row)
    flagged.sort(key=lambda f: f["seen"] - f["usually_seen"] * f["labels"])
    judged = sum(int(c[0].sum()) >= min_n for c in photos.values()) - len(unjudged)
    msg = f"{judged} photos with {min_n}+ labels compared"
    if flagged:
        f = flagged[0]
        msg = (f"{len(flagged)} of {judged} photos have labels the model barely reacts to, though it finds the same "
               f"classes in other photos (worst: {f['photo']}, {f['seen']} of {f['labels']} seen, about "
               f"{f['usually_seen']:.0%} expected) — look at these labels: wrong, shifted, or a hard photo")
    elif judged:
        msg += "; the model reacts to the labels in all of them about as usual"
    if unjudged:
        msg += f"; {len(unjudged)} not judged (the model rarely finds their classes in other photos)"
    return Result("unseen_labels", "WARN" if flagged else "PASS" if judged else "SKIP", msg,
                  {"flagged": flagged[:60], "not_judged": unjudged[:20]})
