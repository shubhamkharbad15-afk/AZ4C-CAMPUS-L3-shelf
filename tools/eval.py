"""Measure the classical detector against labels.json: per-class P/R, AP@0.5, mAP@0.5,
gap counts per shelf. All metrics are in [0, 1].

    python tools/eval.py [n_images] [--start i] [-v]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shelf import detect  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"
CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0.0


def average_precision(dets, gts, iou_thr=0.5):
    """AP for one class in one image, greedy IoU matching by descending score.

    AP = sum over the recall levels actually reached of the precision at that level.
    Returns (ap, tp, fp, fn). All in [0, 1] / non-negative ints.
    """
    dets = sorted(dets, key=lambda d: -d["score"])
    used = [False] * len(gts)
    tp_flags = []
    for det in dets:
        best, bi = 0.0, -1
        for i, gb in enumerate(gts):
            if used[i]:
                continue
            v = iou(det["box"], gb)
            if v > best:
                best, bi = v, i
        if best >= iou_thr:
            used[bi] = True
            tp_flags.append(True)
        else:
            tp_flags.append(False)
    ngt = len(gts)
    if ngt == 0:
        return (1.0 if not dets else 0.0), len(tp_flags), (0 if not dets else len(tp_flags)), 0
    # skip detections with score < 0.5? No: mAP counts all returned dets.
    tp_run, ap = 0, 0.0
    for i, is_tp in enumerate(tp_flags):
        if is_tp:
            tp_run += 1
            ap += tp_run / (i + 1) * (1.0 / ngt)      # precision * delta-recall
    tp = sum(tp_flags)
    return ap, tp, len(tp_flags) - tp, ngt - tp


def evaluate(names, labels, plan, verbose=False):
    per_class = {c: [0, 0, 0] for c in CLASSES}        # tp, fp, fn
    ap_sum = {c: 0.0 for c in CLASSES}
    gap_ok = 0
    gap_total = 0
    for n in names:
        dets = detect(DATA / "images" / n)
        gts = labels[n]
        for c in CLASSES:
            g = [d["box"] for d in gts if d["label"] == c]
            d = [d for d in dets if d["label"] == c]
            ap, tp, fp, fn = average_precision(d, g)
            per_class[c][0] += tp
            per_class[c][1] += fp
            per_class[c][2] += fn
            ap_sum[c] += ap
            assert 0 <= ap <= 1.000001, ap
        def per_shelf(src):
            return [sum(1 for d in src if d["label"] == "gap" and d.get("score", 1) >= 0.5
                        and s["y1"] <= (d["box"][1] + d["box"][3]) / 2 < s["y2"])
                    for s in plan[n]["shelves"]]
        for a, b in zip(per_shelf(dets), per_shelf(gts)):
            gap_total += 1
            gap_ok += a == b
        if verbose:
            bad = [(i, a, b) for i, (a, b) in enumerate(zip(per_shelf(dets), per_shelf(gts))) if a != b]
            if bad:
                print(f"  {n} gap mismatch: {bad}")
    m = len(names)
    print(f"images: {m}")
    print(f"gap-count per shelf: {gap_ok}/{gap_total} = {gap_ok / max(gap_total, 1):.1%}")
    print(f"{'class':9s} {'P':>6s} {'R':>6s} {'AP@0.5':>7s}  tp/fp/fn")
    meanap = 0.0
    for c in CLASSES:
        tp, fp, fn = per_class[c]
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        ap = ap_sum[c] / m
        assert 0 <= p <= 1 and 0 <= r <= 1 and 0 <= ap <= 1, (c, p, r, ap)
        meanap += ap
        print(f"{c:9s} {p:6.2f} {r:6.2f} {ap:7.3f}  {tp}/{fp}/{fn}")
    print(f"mAP@0.5 (7 classes): {meanap / 7:.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = int(args[0]) if args and args[0].isdigit() else 50
    start = 250
    if "--start" in args:
        start = int(args[args.index("--start") + 1])
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(labels)[start:start + n]
    evaluate(names, labels, plan, "-v" in args)
