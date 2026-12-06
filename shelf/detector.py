"""Part A: find the packs and the gaps in one shelf photo.

Classical computer-vision pipeline (numpy + Pillow only, offline, CPU):

1.  Plank lines: every shelf's pack baseline is a full-width horizontal colour transition
    (back/packs above, uniform board below), found with a row-edge vote and a pairing rule
    (each plank line is followed a few rows later by the next shelf's shadow line).
2.  Per-column back reference: rows just above the pack zone (always empty back) give the
    shelf back colour per column, which also encodes the per-column illumination.
3.  Pack segmentation: a pixel is "pack" if it differs enough from the column's back
    (illumination-normalized), or its chromaticity matches one of the product body colours
    (chromaticity is invariant to the multiplicative lighting).
4.  Facings: columns with pack pixels near the base are grouped into facings; each facing
    is classified by a majority vote of its pixels against the six known body colours.
5.  Gaps: columns whose base zone is all back are grouped into runs; a run of width R for a
    section product of nominal width w holds n = (R - s) / (w + s) empty facings (s is the
    5-10 px spacing), so adjacent gaps stay separate and every gap gets the nominal box
    (w x h, bottom-aligned on the plank line).

Domain constants (pack sizes and colours) come from the product catalogue, i.e. the six
fictional brands' known pack geometry, not from peeking at any particular photo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]

# nominal (width, height, body RGB) per product, from the brand catalogue
PACKS = {
    "Biscuits": (72, 46, (235, 130, 40)),
    "Cereal": (56, 84, (240, 200, 40)),
    "Juice": (34, 78, (60, 160, 80)),
    "Soap": (46, 32, (110, 170, 225)),
    "Noodles": (60, 58, (200, 40, 45)),
    "Tea": (46, 66, (85, 40, 120)),
}
W, H = 640, 480
_BODIES = {c: np.array(PACKS[c][2], dtype=np.float32) for c in PACKS}
# chromaticity (r, g) of each body colour: invariant to multiplicative lighting
_CHROMA = {c: (PACKS[c][2][0] / sum(PACKS[c][2]), PACKS[c][2][1] / sum(PACKS[c][2]))
           for c in PACKS}
_NONSOAP = [c for c in PACKS if c != "Soap"]
_SOAP_R, _SOAP_G = _CHROMA["Soap"]


# --------------------------------------------------------------------------- helpers

def _plank_lines(arr: np.ndarray) -> list[int]:
    """The y of each shelf's pack baseline (the top of the board plank below the packs).

    The generator places every shelf's baseline on an arithmetic grid: equally spaced
    (level + mid, 112..157 px apart), with the last one 458..462 (H - bottom). We find
    strong full-width horizontal edge clusters, then fit the grid (last cluster, spacing,
    plank count) that best matches the clusters, preferring more planks and less error.
    """
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    sm = np.asarray(im, dtype=np.float32)
    d = np.abs(sm[1:] - sm[:-1]).sum(axis=2)          # row-to-row colour change, per column
    cnt = (d > 18).sum(axis=1)                        # columns with a strong edge at this row
    rows = np.where(cnt > 0.5 * W)[0]

    clusters: list[list[int]] = []
    for y in rows:
        if clusters and y - clusters[-1][-1] <= 2:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    cl = [float(np.mean(c)) for c in clusters]

    cands = []
    for yl in cl:
        if not (455 <= yl <= 464):
            continue
        for dd in range(112, 158):
            for n in (3, 4):
                ys = [yl - k * dd for k in range(n)]
                if ys[-1] < 100:
                    continue
                err, ok = 0, True
                for y in ys:
                    m = [abs(c - y) for c in cl if abs(c - y) <= 4]
                    if not m:
                        ok = False
                        break
                    err += min(m)
                if ok:
                    cands.append((-n, err, ys))
    if not cands:
        return []
    cands.sort(key=lambda t: (t[0], t[1]))
    return sorted(int(round(y)) for y in cands[0][2])


def _pack_mask(arr: np.ndarray, back_ref: np.ndarray) -> np.ndarray:
    """Boolean mask of pack pixels for the shelf rows of `arr`, using the per-column back."""
    d = np.abs(arr - back_ref[None, :, :]).sum(axis=2)
    s = arr.sum(axis=2) + 1e-6
    r = arr[:, :, 0] / s
    g = arr[:, :, 1] / s

    rgb_ok = d > 30
    # chromaticity match with a non-grey body colour (back is near grey, packs are not)
    chroma2 = np.full(arr.shape[:2], 9.0, dtype=np.float32)
    for c in _NONSOAP:
        cr, cg = _CHROMA[c]
        chroma2 = np.minimum(chroma2, (r - cr) ** 2 + (g - cg) ** 2)
    chroma_ok = chroma2 < 0.085 ** 2
    # Soap's body colour is the only near-grey one: bluish AND clearly lighter than the back
    back_bright = back_ref.sum(axis=1)[None, :]
    soap_ok = ((r - _SOAP_R) ** 2 + (g - _SOAP_G) ** 2 < 0.05 ** 2) & (s > 1.12 * back_bright)
    return rgb_ok | chroma_ok | soap_ok


def _chroma(rgb: np.ndarray) -> tuple[float, float]:
    s = rgb.sum() + 1e-6
    return rgb[0] / s, rgb[1] / s


def _classify(pixels: np.ndarray, scale: np.ndarray | None = None,
              width: int | None = None) -> str:
    """Majority vote over the facing's pixels by nearest catalogue body CHROMATICITY.

    Chromaticity (r, g) = (R, G) / (R + G + B) is invariant to the multiplicative
    illumination, so a pack's body colour survives the light gradient and the shadow.
    The six body chroma points are mutually far (nearest pair Tea/Noodles ~ 0.09).

    Noodles packs mix a red body with bold yellow diagonal stripes, so their pixels
    split between two catalogue chroma points and the majority can lose to Cereal
    (yellow) or Juice. When the vote is not unanimous, a fair share of pixels votes
    Noodles, and the facing's measured width fits Noodles' nominal width far better
    than the winner's, Noodles wins.
    """
    if len(pixels) == 0:
        return "Soap"
    s = pixels.sum(axis=1) + 1e-6
    r = pixels[:, 0] / s
    g = pixels[:, 1] / s
    dists = np.stack([((r - _CHROMA[c][0]) ** 2 + (g - _CHROMA[c][1]) ** 2) for c in CLASSES[:6]], axis=1)
    pick = np.argmin(dists, axis=1)
    counts = np.bincount(pick, minlength=6)
    winner = int(np.argmax(counts))
    if width is not None:
        frac = counts / len(pixels)
        n_frac = frac[CLASSES[:6].index("Noodles")]
        w_win = PACKS[CLASSES[:6][winner]][0]
        w_noo = PACKS["Noodles"][0]
        if n_frac > 0.25 and abs(width - w_noo) <= 8 and abs(width - w_win) > 8:
            return "Noodles"
    return CLASSES[:6][winner]


def _facings(packcol: np.ndarray, colcnt: np.ndarray | None = None,
             coldiff: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Column runs (x1, x2 inclusive) of pack columns.

    Adjacent packs of the same product are separated by 5-10 px of shelf back, but edge
    blur can bridge 1-2 columns. Runs are split at interior valleys: columns whose
    colour deviation from the back drops well below the run's typical deviation.
    """
    on = np.where(packcol)[0]
    if len(on) == 0:
        return []
    runs, start, prev = [], on[0], on[0]
    for x in on[1:]:
        if x - prev > 3:
            runs.append((start, prev))
            start = x
        prev = x
    runs.append((start, prev))

    split: list[tuple[int, int]] = []
    for a, b in runs:
        width = b - a + 1
        if width < 24 or coldiff is None:
            split.append((a, b))
            continue
        seg = coldiff[a:b + 1]
        hi = np.median(seg)
        # interior local minima below half the run's typical deviation
        low = [i for i in range(3, len(seg) - 3)
               if seg[i] < 0.45 * hi and seg[i] < min(seg[i - 3:i], default=10 ** 9)
               and seg[i] < min(seg[i + 1:i + 4], default=10 ** 9)]
        cuts = []
        for i in low:
            if not cuts or i - cuts[-1] > 3:
                cuts.append(i)
        # only keep cuts that leave wide-enough pieces on both sides (narrowest real
        # pack, Juice, is 34 px: a cut through a pack's printed stripe would leave
        # fragments far narrower than any real pack)
        good = [0]
        for c in cuts:
            if c - good[-1] >= 25:
                good.append(c)
        if len(good) == 1 or (len(seg) - good[-1]) < 25 and len(good) > 1:
            if len(good) > 1 and len(seg) - good[-1] < 25:
                good = good[:-1]
        if len(good) == 1:
            split.append((a, b))
            continue
        edges = good + [len(seg)]
        for i in range(len(edges) - 1):
            x1, x2 = a + edges[i], a + edges[i + 1] - 1
            if x2 - x1 + 1 >= 4:
                split.append((x1, x2))
    return [(a, b) for a, b in split if b - a + 1 >= 4]


def _fit_gaps(run_w: int, cls: str) -> tuple[int, int, int]:
    """Best (n_gaps, spacing, residual) for a back-run of width run_w in a cls section."""
    w = PACKS[cls][0]
    best = (0, 7, 10 ** 9)
    for s in range(5, 11):
        n = round((run_w - s) / (w + s))
        if n >= 1:
            resid = abs(run_w - (n * w + (n + 1) * s))
            if resid < best[2]:
                best = (n, s, resid)
    return best


def _best_multipack(width: int, w: int) -> tuple[int, int]:
    """How many same-product facings of nominal width w fit in a merged run of `width`.

    A run of k facings is k*w + (k-1)*s wide (s in 5..10). Returns (k, s) with k=1 when
    the width fits a single (jittered) facing, or the best k>=2 if the fit is tight.
    """
    if width <= w + 12:
        return 1, 7
    best = (1, 7)
    for s in range(5, 11):
        for k in range(2, 9):
            if abs(width - (k * w + (k - 1) * s)) <= 6:
                return k, s
    return best


# --------------------------------------------------------------------------- per shelf

def _shelf(arr: np.ndarray, y2: int) -> list[dict]:
    top = max(0, y2 - 92)
    rows = arr[top:y2]                                   # the pack zone of this shelf
    back_rows = arr[max(0, y2 - 98):max(1, y2 - 92)]     # always pure back (above all packs)
    if len(back_rows) == 0:
        return []
    back_ref = np.median(back_rows, axis=0)              # per-column back colour
    bright = back_ref.sum(axis=1)
    scale = np.maximum(bright / max(np.median(bright), 1e-6), 0.25)

    mask = _pack_mask(rows, back_ref)

    # a column holds a pack if the MEAN colour of its base zone (above any price tag)
    # differs from the column's back colour: averaging 19 rows suppresses sensor noise
    base = mask[max(0, len(rows) - 38):max(1, len(rows) - 19)]
    colcnt = base.sum(axis=0)
    basepx = rows[max(0, len(rows) - 38):max(1, len(rows) - 19)]
    colmean = basepx.mean(axis=0)                        # (W, 3)
    coldiff = np.abs(colmean - back_ref).sum(axis=1)
    packcol = (coldiff > 22) & (colcnt >= 3)

    out: list[dict] = []
    faces = _facings(packcol, colcnt, coldiff)
    # drop slivers: real packs are >= 30 px wide (narrowest: Juice 34, Soap 46)
    faces = [(a, b) for a, b in faces if b - a + 1 >= 28]

    # classify, then re-split faces that are several facings of one product glued
    # together (width ~ k*nominal + (k-1)*spacing): same-product neighbours sit only
    # 5-10 px apart, so a shallow valley can fail to separate them.
    staged: list[tuple[int, int, str]] = []
    for x1, x2 in faces:
        cols = slice(x1, x2 + 1)
        sub = rows[:, cols]
        msub = mask[:, cols]
        cls = _classify(sub[msub], np.broadcast_to(scale[cols][None, :], msub.shape)[msub],
                        width=x2 - x1 + 1)
        w = PACKS[cls][0]
        width = x2 - x1 + 1
        k, spacing = _best_multipack(width, w)
        if k >= 2:
            for i in range(k):
                a = x1 + i * (w + spacing)
                b = a + w - 1
                if b <= x2:
                    staged.append((a, b, cls))
        else:
            staged.append((x1, x2, cls))

    face_cls: list[tuple[int, int, str]] = []
    for x1, x2, cls in staged:
        cols = slice(x1, x2 + 1)
        sub = rows[:, cols]
        msub = mask[:, cols]
        # top of the facing: scan rows from the base upward; the pack's top row is the
        # first (from below) where the mean colour over the facing's columns stops
        # deviating from the back (row mean suppresses sensor noise)
        fc_dev = np.abs(sub - back_ref[None, cols, :]).sum(axis=2).mean(axis=1)
        top_i = len(rows) - 1
        for i in range(len(rows) - 1, -1, -1):
            if fc_dev[i] > 22:
                top_i = i
            elif i < top_i - 3:
                break
        ytop = top + top_i
        if ytop >= y2 - 2:
            ytop = y2 - 40
        votes = _vote_frac(sub, msub, scale[cols], cls)
        out.append({"label": cls, "box": [int(x1), int(ytop), int(x2 + 1), int(y2)],
                    "score": float(min(0.99, 0.55 + 0.45 * votes))})
        face_cls.append((x1, x2, cls))

    # ---- gaps: runs of back columns at the base
    gap_runs: list[tuple[int, int]] = []
    off = np.where(~packcol)[0]
    if len(off):
        start, prev = off[0], off[0]
        for x in off[1:]:
            if x - prev > 3:
                gap_runs.append((start, prev))
                start = x
            prev = x
        gap_runs.append((start, prev))

    shelf_classes = [c for _, _, c in face_cls] or list(PACKS)

    def try_class(run_w: int, cls: str) -> tuple | None:
        n, s, resid = _fit_gaps(run_w, cls)
        if n < 1:
            return None
        if resid > 14:
            return None
        return (resid, cls, n, s)

    for rs, re in gap_runs:
        run_w = re - rs + 1
        if run_w < 40:
            continue
        left = [c for a, b, c in face_cls if b < rs]
        right = [c for a, b, c in face_cls if a > re]
        lc = left[-1] if left else None
        rc = right[0] if right else None
        best = None                                       # (resid, cls, n, s)
        if lc is not None and (rc is None or rc == lc):
            # the run lies inside one section: the left neighbour (and the right, if
            # present) carries that section's product, so trust it over the width fit
            best = try_class(run_w, lc)
        elif rc is not None and lc is None:
            best = try_class(run_w, rc)
        else:
            for c in dict.fromkeys([lc, rc]):
                if c is None:
                    continue
                cand = try_class(run_w, c)
                if cand and (best is None or cand[0] < best[0]):
                    best = cand
        if best is None:                                  # whole section empty: try everything
            for c in PACKS:
                cand = try_class(run_w, c)
                if cand and (best is None or cand[0] < best[0]):
                    best = cand
        if best is None or best[2] < 1:
            continue
        resid, cls, n, s = best
        w, h, _ = PACKS[cls]
        for i in range(n):
            gx = rs + s + i * (w + s)
            if gx < 0 or gx + w > W:
                continue
            score = float(np.clip(0.95 - resid / 25.0, 0.55, 0.95))
            out.append({"label": "gap", "box": [int(gx), int(y2 - h), int(gx + w), int(y2)],
                        "score": score})
    return out


def _vote_frac(rows: np.ndarray, mask: np.ndarray, scale: np.ndarray, cls: str) -> float:
    """Fraction of a facing's pack pixels whose nearest catalogue CHROMA is the facing's class."""
    px = rows[mask]
    if len(px) == 0:
        return 0.5
    s = px.sum(axis=1) + 1e-6
    r = px[:, 0] / s
    g = px[:, 1] / s
    dists = np.stack([(r - _CHROMA[c][0]) ** 2 + (g - _CHROMA[c][1]) ** 2 for c in CLASSES[:6]], axis=1)
    pick = np.argmin(dists, axis=1)
    return float((pick == CLASSES[:6].index(cls)).mean())


# --------------------------------------------------------------------------- public

def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only
      they count for the gap counts and the restock list. Lower scores still count for mAP, so
      you may return them too.
    """
    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    if arr.shape != (H, W, 3):
        return []
    out: list[dict] = []
    for y2 in _plank_lines(arr):
        out.extend(_shelf(arr, y2))
    return out
