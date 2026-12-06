"""Prototype: robust plank-line (shelf baseline) detection via arithmetic grid fit."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def clusters(arr):
    im = np.asarray(Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)), float)
    d = np.abs(im[1:] - im[:-1]).sum(2)
    cnt = (d > 18).sum(1)
    rows = np.where(cnt > 0.5 * 640)[0]
    cl = []
    for y in rows:
        if cl and y - cl[-1][-1] <= 2:
            cl[-1].append(y)
        else:
            cl.append([y])
    return [float(np.mean(c)) for c in cl]


def planks(cl):
    cands = []
    for yl in cl:
        if not (455 <= yl <= 464):
            continue
        for d in range(112, 158):
            for n in (3, 4):
                ys = [yl - k * d for k in range(n)]
                if ys[-1] < 100:
                    continue
                err = 0
                ok = True
                for y in ys:
                    m = [abs(c - y) for c in cl if abs(c - y) <= 4]
                    if not m:
                        ok = False
                        break
                    err += min(m)
                if ok:
                    cands.append((-n, err, ys))
    if not cands:
        return None
    cands.sort(key=lambda t: (t[0], t[1]))
    return [round(y) for y in cands[0][2]]


if __name__ == "__main__":
    plan = json.loads((DATA / "planogram.json").read_text())
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    ok, tot, bad = 0, 0, []
    for n in list(plan)[:limit]:
        arr = np.asarray(Image.open(DATA / "images" / n).convert("RGB"), float)
        p = planks(clusters(arr))
        true = [s["y2"] for s in plan[n]["shelves"]]
        pred = sorted(p) if p else []
        good = p is not None and len(pred) == len(true) and all(abs(a - b) <= 2 for a, b in zip(pred, true))
        ok += good
        tot += 1
        if not good:
            bad.append((n, pred, true))
    print("exact", ok, "/", tot)
    for b in bad[:10]:
        print(b)
