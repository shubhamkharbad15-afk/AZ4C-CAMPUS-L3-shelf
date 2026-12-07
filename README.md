# AZ4C Campus Challenge — Level 3: Empty Shelf Detection

> Automated detection of empty product facings (gaps) in supermarket shelf photos, with a restock recommendation list generated per planogram section.

---

## Problem statement

Nimbus Mart (a fictional supermarket chain) loses sales when shelves run empty. Today, staff walk the aisles twice a day to spot gaps manually. Nimbus Mart has installed fixed cameras in front of every shelf bay and needs a software system that:

1. Identifies every product pack and every empty facing (gap) in a shelf photo.
2. Looks up the planogram to determine which product belongs in that gap.
3. Outputs an actionable restock list such as: `Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits`

---

## Features

- **Classical computer-vision detector** — works offline, needs only numpy and Pillow, no ML weights, no GPU.
- **Restock-list generator** — maps gaps to planogram sections and produces sorted, formatted recommendations.
- **Accurate on synthetic data** — mAP@0.5 = 0.981, gap-count accuracy 98.3% on 50 held-out photos.
- **Fast** — ~110 ms per photo on a CPU; 50 photos in about 5.5 seconds.
- **YOLOv8n comparison** — a fine-tuned YOLO detector is included as an alternative approach (see RESEARCH.md).
- **12 automated tests** covering format validation, geometry, determinism, edge cases, and end-to-end pipeline.

---

## Supported product classes

| Class | Brand | Body colour | Nominal size (w × h px) |
|---|---|---|---|
| Biscuits | KRUMBLO | Orange | 72 × 46 |
| Cereal | OATORA | Yellow | 56 × 84 |
| Juice | FRUZZ | Green | 34 × 78 |
| Soap | MOONDEW | Light blue | 46 × 32 |
| Noodles | ZOOMZ | Red | 60 × 58 |
| Tea | TEALUME | Purple | 46 × 66 |
| gap | — | Shelf back | Nominal pack size |

---

## Detection workflow

```
shelf photo (640×480 JPEG)
        │
        ▼
  _plank_lines()         ← arithmetic grid fit to find shelf baselines
        │
        ▼
  _pack_mask()           ← per-column back reference + illumination estimate
        │
        ▼
  _facings()             ← column grouping with valley splitting
        │
        ▼
  _classify()            ← chromaticity majority vote (illumination invariant)
        │
        ▼
  gap detection          ← nominal-width fitting on back-coloured runs
        │
        ▼
  detect() output: [{"label": ..., "box": [x1,y1,x2,y2], "score": ...}, ...]
        │
        ▼
  restock()              ← gap → planogram section → sorted restock lines
        │
        ▼
  "Aisle 1, bay 1, shelf 2: 1 gap, restock Cereal"
```

### Pipeline details

1. **Plank lines.** Each shelf's pack baseline is a full-width colour transition. The generator places baselines on an arithmetic grid (equal spacing 112–157 px, the last one at y = 458–462). Full-width horizontal edge clusters are found, then the best-matching grid is fitted — exact on all 300 generated photos.

2. **Back reference.** Rows just above the pack zone are always pure back (packs are at most 87 px tall, shelf height is at least 101 px). Their per-column median gives the back colour and encodes the per-column illumination.

3. **Pack columns.** A column holds a pack when the mean colour of its 19-row base zone (above price tags) deviates from the back colour. Averaging over 19 rows suppresses sensor noise, which otherwise dominates on dark backs.

4. **Facings.** Pack columns are grouped into runs and split at relative valleys of the colour-deviation signal (keeping fragments at least 25 px wide to avoid splitting Juice packs at their white stripe). Merged same-product runs are re-split by nominal pack width.

5. **Classification.** Chromaticity r = R/(R+G+B), g = G/(R+G+B) is invariant to the multiplicative lighting (global brightness × per-column gradient × shadow). Each facing is labelled by majority vote of its pixels' nearest catalogue chromaticity. Noodles (red body + yellow stripes) gets a width-aware tie-break.

6. **Gaps.** Runs of back columns at the base hold n = (run\_w − s)/(w + s) empty facings of the section's product (s = inter-facing spacing ≈ 5–10 px). Each gap gets the product's nominal box, bottom-aligned on the plank line, keeping adjacent gaps separate.

---

## Project structure

```
AZ4C-CAMPUS-L3-shelf-starter/
├── shelf/
│   ├── __init__.py        # exports CLASSES, detect, restock
│   ├── detector.py        # Part A: detect(image_path) → list[dict]
│   └── restock.py         # Part B: restock(detections_by_image, planogram) → list[str]
├── tests/
│   ├── test_sample.py          # starter tests (required)
│   ├── test_detector.py        # format, geometry, determinism, gap-overlap
│   ├── test_restock_groundtruth.py  # restock from true labels reproduces restock.txt
│   └── test_end_to_end.py      # full pipeline + invalid-path handling
├── tools/
│   ├── eval.py            # evaluate classical detector (P/R/AP/mAP/gap-count)
│   ├── eval_yolo.py       # evaluate YOLOv8n using same methodology
│   ├── make_restock.py    # end-to-end runner: detect → restock list
│   ├── train_yolo.py      # fine-tune YOLOv8n (Approach B)
│   └── planks.py          # standalone plank-detection accuracy prototype
├── data/
│   └── generate.py        # personalised dataset generator (do not modify)
├── conftest.py            # adds repo root to sys.path
├── requirements.txt       # numpy, Pillow, pytest
├── README.md
├── RESEARCH.md
└── .gitignore
```

---

## Installation (Windows, Python 3.10+)

```bat
:: Clone the repository
git clone https://github.com/shubhamkharbad15-afk/AZ4C-CAMPUS-L3-shelf
cd AZ4C-CAMPUS-L3-shelf

:: Install dependencies
pip install -r requirements.txt
```

The shipped classical detector uses only **numpy**, **Pillow**, and **pytest** — no CUDA, no torch, no model weights.

---

## Dataset generation

The dataset is personalised per student. Generate it with **your invitation email**:

```bat
python data\generate.py --me shubhamkharbad15@gmail.com
```

This writes about 30 MB of images, labels, and annotations to `data/shelves/` in about 30 seconds. The folder is in `.gitignore` and must not be committed. The graders regenerate it from the same email to verify results.

| File | Contents |
|---|---|
| `images/shelf_0001.jpg` … | 300 photos, 640×480 |
| `labels/shelf_0001.txt` … | YOLO format: `class_id cx cy w h` (normalised) |
| `labels.json` | Same boxes in pixels: `[{"label": ..., "box": [x1,y1,x2,y2]}]` |
| `planogram.json` | Per photo: location, shelf y-bands, section x-bands, product |
| `restock.txt` | Ground-truth restock list (from true boxes) |
| `data.yaml`, `train.txt`, `val.txt` | Ultralytics YOLO configuration |

---

## Running the detector

```python
from shelf import detect

detections = detect("data/shelves/images/shelf_0001.jpg")
# Returns: [{"label": "Biscuits", "box": [8, 179, 82, 227], "score": 0.84}, ...]
```

Or from the command line:

```bat
python -c "from shelf import detect; import json; print(json.dumps(detect('data/shelves/images/shelf_0001.jpg'), indent=2))"
```

---

## Generating the restock list

```bat
:: Restock list for all 300 photos (printed to stdout)
python tools\make_restock.py

:: Limit to first 10 photos and save to a file
python tools\make_restock.py --limit 10 --out restock_predicted.txt
```

Programmatic use:

```python
import json
from shelf import detect, restock

plan = json.load(open("data/shelves/planogram.json"))
names = list(plan)[:5]
detections = {n: detect(f"data/shelves/images/{n}") for n in names}
lines = restock(detections, plan)
print("\n".join(lines))
```

---

## Running tests

```bat
python -m pytest -v
```

Expected: **12 passed**.

| Test file | What it checks |
|---|---|
| `test_sample.py` | Required starter tests: restock format, detect format, gap-count ≥ 80% on first 10 photos |
| `test_detector.py` | Valid boxes, nominal gap dimensions, determinism, non-overlapping gaps |
| `test_restock_groundtruth.py` | True boxes → restock list matches `restock.txt` exactly; score filtering; boundary intervals |
| `test_end_to_end.py` | detect → restock pipeline on 10 photos; `FileNotFoundError` on invalid path |

---

## Evaluation

### Classical detector (shipped implementation)

```bat
:: Validation set (photos 251–300)
python tools\eval.py 50

:: Training set sample (photos 1–50)
python tools\eval.py 50 --start 0
```

### YOLO comparison

```bat
:: Requires: pip install ultralytics
:: Training: python tools\train_yolo.py --epochs 30
:: Evaluation (needs runs/yolov8n_shelf/weights/best.pt):
python tools\eval_yolo.py 50
```

---

## Measured performance

All results measured on this machine (Windows, Python 3.10, CPU only). Evaluation script: `tools/eval.py` (classical) and `tools/eval_yolo.py` (YOLO), identical methodology.

### Validation set — photos 251–300 (50 images, never used for tuning)

| Class | P | R | AP@0.5 |
|---|---|---|---|
| Biscuits | 1.00 | 0.97 | 0.970 |
| Cereal | 0.99 | 1.00 | 0.992 |
| Juice | 0.97 | 1.00 | 1.000 |
| Soap | 1.00 | 0.94 | 0.960 |
| Noodles | 1.00 | 0.99 | 0.996 |
| Tea | 0.95 | 1.00 | 0.993 |
| gap | 0.96 | 0.96 | 0.958 |
| **mAP@0.5** | | | **0.981** |

- Gap-count per shelf correct: **98.3%** (174/177)
- Restock lines exactly right: **98.5%** (191/194 sections)
- Inference: **~110 ms/photo** (CPU)

### Training set sample — photos 1–50

| mAP@0.5 | Gap-count accuracy | ms/photo |
|---|---|---|
| 0.964 | 96.6% | ~110 ms |

### Classical vs YOLOv8n comparison (validation set)

| Metric | Classical (shipped) | YOLOv8n (22 epochs) |
|---|---|---|
| mAP@0.5 | 0.981 | 0.995 |
| gap precision / recall | 0.96 / 0.96 | 0.85 / 0.97 |
| gap false positives | 10 | 46 |
| gap-count per shelf | **98.3%** | 90.4% |
| restock lines exact | **98.5%** | — |
| time / photo (CPU) | **~110 ms** | ~200–370 ms |
| install size | **~50 MB** | ~2 GB |
| licence | BSD-3 / MIT | AGPL-3.0 |

See `RESEARCH.md` for the full analysis and reasoning.

---

## Technology stack

| Library | Version | Licence | Purpose |
|---|---|---|---|
| Python | 3.10+ | PSF | Language |
| numpy | ≥ 1.24 | BSD-3-Clause | Array maths, image processing |
| Pillow | ≥ 10.0 | MIT-CMU | Image loading, blurring |
| pytest | ≥ 7.0 | MIT | Test framework |
| ultralytics | 8.x (optional) | **AGPL-3.0** | YOLO comparison only |
| torch | 2.x (optional) | BSD-3-Clause | YOLO comparison only |

The shipped detector (`detect()`) requires only numpy and Pillow. `ultralytics` and `torch` are needed only to train or run the YOLO comparison; they are **not** in `requirements.txt`.

---

## Limitations and future improvements

- **Whole-empty-section inference:** a shelf face with no packs at all falls back to width-fit across all products; using the planogram's inter-facing pitch directly would make it exact.
- **Gap x-position precision:** gaps are placed from the fitted spacing rather than sub-pixel edge evidence; a local edge refinement would tighten IoU further.
- **Soap recall (0.94):** Soap is the shortest pack (32 px); the base zone overlaps price tags in some renderings.
- **Real-store robustness:** perspective distortion warps the arithmetic grid assumption; occlusion and transparent wrappers break colour segmentation. A `torchvision` Faster R-CNN (BSD-3-Clause) fine-tuned on labelled real-store photos would be a better fit for production.

---

## AI usage disclosure

Kiro (an AI coding assistant) was used throughout this project. Specifically:

- **Architecture analysis** — the agent read and explained the starter codebase, generator, and hidden-test contracts before any code was written.
- **Implementation** — the classical detector pipeline (plank-grid fitting, chromaticity classification, gap width fitting, column-mean noise suppression, valley splitting) was developed iteratively: I directed each design decision, the agent wrote candidate code, and I approved or rejected based on measured metrics.
- **Debugging** — Noodles misclassification traced to stripe-pixel chroma ambiguity; Soap false positives traced to sliver fragments from valley splits; gap misses on dark backs traced to per-pixel noise.
- **Evaluation harness** — `tools/eval.py` and `tools/eval_yolo.py` written by the agent and verified by me against expected properties (AP in [0,1], greedy IoU ≥ 0.5 matching).
- **Documentation** — this README and RESEARCH.md were drafted by the agent and reviewed/corrected by me.
- **YOLO training** — `tools/train_yolo.py` and `tools/eval_yolo.py` written by the agent; training launched and monitored by me.

All design decisions, metric interpretations, and final approval of changes were mine. The video explanation will be in my own words.

---

## Your notes

**How to run:** see the installation, dataset generation, and running sections above. The dataset must be regenerated with your invitation email before running tests or evaluation.

**What was hard:**
- Sensor noise on dark shelf backs triggered false pack detections; solved by deciding on column-mean deviation over a 19-row base zone instead of per-pixel thresholding.
- Adjacent packs of the same product are only 5–10 px apart; edge blur bridges them; solved with relative-valley splitting on the colour-deviation signal plus nominal-width re-splitting.
- Noodles' yellow diagonal stripes split its pixels between two catalogue chroma points; solved with a width-aware tie-break.

**What I would improve with more time:** sub-pixel gap edge refinement; whole-empty-section handling via planogram pitch; a Faster R-CNN (BSD-3) comparison for the commercial-licence scenario.

**AI tools:** see the AI usage disclosure section above.
