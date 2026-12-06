"""Evaluate the fine-tuned YOLOv8n with the SAME methodology as tools/eval.py:
greedy IoU >= 0.5 matching by descending score, AP = sum of precision * delta-recall,
per-class P/R/AP, mAP over the 7 classes, gap-count per shelf, timing.

    python tools/eval_yolo.py [n_images] [--start i] [--weights path]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"
CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]
ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0.0


def average_precision(dets, gts, iou_thr=0.5):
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
    tp_run, ap = 0, 0.0
    for i, is_tp in enumerate(tp_flags):
        if is_tp:
            tp_run += 1
            ap += tp_run / (i + 1) * (1.0 / ngt)
    tp = sum(tp_flags)
    return ap, tp, len(tp_flags) - tp, ngt - tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=50)
    ap.add_argument("--start", type=int, default=250)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--weights", type=str, default=str(ROOT / "runs" / "yolov8n_shelf" / "weights" / "best.pt"))
    args = ap.parse_args()

    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(labels)[args.start:args.start + args.n]

    model = YOLO(args.weights)
    per_class = {c: [0, 0, 0] for c in CLASSES}
    ap_sum = {c: 0.0 for c in CLASSES}
    gap_ok = gap_total = 0
    t0 = time.time()
    for n in names:
        r = model(DATA / "images" / n, conf=args.conf, verbose=False, device="cpu")[0]
        dets = [{"label": CLASSES[int(c)], "box": [float(v) for v in b[:4]],
                 "score": float(s)} for c, b, s in
                zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)]
        gts = labels[n]
        for c in CLASSES:
            g = [d["box"] for d in gts if d["label"] == c]
            d = [d for d in dets if d["label"] == c]
            apv, tp, fp, fn = average_precision(d, g)
            per_class[c][0] += tp
            per_class[c][1] += fp
            per_class[c][2] += fn
            ap_sum[c] += apv

        def per_shelf(src):
            return [sum(1 for d in src if d["label"] == "gap" and d.get("score", 1) >= 0.5
                        and s["y1"] <= (d["box"][1] + d["box"][3]) / 2 < s["y2"])
                    for s in plan[n]["shelves"]]
        for a, b in zip(per_shelf(dets), per_shelf(gts)):
            gap_total += 1
            gap_ok += a == b

    dt = (time.time() - t0) / len(names)
    m = len(names)
    print(f"images: {m}   conf threshold: {args.conf}   time/image: {dt*1000:.0f} ms")
    print(f"gap-count per shelf: {gap_ok}/{gap_total} = {gap_ok / max(gap_total, 1):.1%}")
    print(f"{'class':9s} {'P':>6s} {'R':>6s} {'AP@0.5':>7s}  tp/fp/fn")
    meanap = 0.0
    for c in CLASSES:
        tp, fp, fn = per_class[c]
        p = tp / max(tp + fp, 1)
        rr = tp / max(tp + fn, 1)
        apv = ap_sum[c] / m
        assert 0 <= p <= 1 and 0 <= rr <= 1 and 0 <= apv <= 1
        meanap += apv
        print(f"{c:9s} {p:6.2f} {rr:6.2f} {apv:7.3f}  {tp}/{fp}/{fn}")
    print(f"mAP@0.5 (7 classes): {meanap / 7:.3f}")


if __name__ == "__main__":
    main()
