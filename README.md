# AZ4C Campus Assignment, Level 3: Empty Shelf Detection

Welcome. This is the Level 3 problem of AZ4C's campus drive (computer vision). It should take **about 10 to 12
hours**, and you have **3 days** to submit it. You only need free tools: Python 3.10 or newer, Git, a GitHub account,
and (if you want to train a model) a free Google Colab GPU.

> **Keep the `shelf` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

Nimbus Mart is a (fictional) supermarket chain. When a shelf goes empty, customers walk away and the sale is lost.
Today a person walks the aisles twice a day to spot gaps. Nimbus Mart has put a fixed camera in front of each shelf
bay and wants a restock list from the photos, like this:

```
Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits
```

## The problem

Each photo shows one bay with 3 or 4 shelves. There are 6 products (all fictional brands): **Biscuits, Cereal,
Juice, Soap, Noodles, Tea**. Each has its own pack size and colours. A **gap** is one empty facing: the space where
one pack should stand. The photos are not perfect: the light changes, one side can be darker, there can be a shadow,
price tags hide the bottom of some packs, and there is blur, noise and JPEG compression.

The **planogram** says which product belongs on which part of each shelf. You use it to turn gaps into the list.

## Research first (15 points)

Before you build, compare **two** ways to detect the packs and the gaps, and write it up in `RESEARCH.md` (one page).
Some options:

- a small pretrained **YOLO** model (for example YOLOv8n or YOLO11n from Ultralytics), fine-tuned on your images in
  free Google Colab;
- a **torchvision** detector (for example Faster R-CNN with a MobileNet backbone), fine-tuned the same way;
- **classical computer vision** with numpy and Pillow: colours, edges, the empty back of the shelf, the pack sizes.

Say what you compared, what you chose and why, how many images you labelled or used, and one number that shows it
works: the **mAP@0.5** on images you kept aside. Explain mAP in your own words (what IoU 0.5 means, and what
precision and recall are).

These photos are synthetic, so they are simpler than real store photos. A careful classical method can do well here.
Whatever you choose, tell us what would change on real photos.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** photos in `data/shelves/` (about 30 seconds, about 30 MB):

| File | What it is |
| --- | --- |
| `images/shelf_0001.jpg` ... | 300 photos, 640x480 |
| `labels/shelf_0001.txt` ... | YOLO labels: `class_id cx cy w h` (0 to 1) |
| `labels.json` | the same boxes in pixels: `{"shelf_0001.jpg": [{"label": "Tea", "box": [x1, y1, x2, y2]}]}` |
| `planogram.json` | for each photo: the location and, per shelf, its rows (`y1`, `y2`) and sections (`x1`, `x2`, product) |
| `restock.txt` | the right restock list for these 300 photos (made from the true boxes) |
| `data.yaml`, `train.txt`, `val.txt` | ready for Ultralytics: first 250 photos to train, last 50 to check |

Every student gets different photos, so please use your invitation email: we make new photos from it to check your
work. Don't commit `data/shelves/` (it is in `.gitignore`). In Colab, clone your repo and run `generate.py` there.

## Part A: detect (required)

Write `detect(image_path)` in `shelf/detector.py`. It returns every pack and every gap in one photo:

```python
[{"label": "Biscuits", "box": [x1, y1, x2, y2], "score": 0.93}, {"label": "gap", "box": [...], "score": 0.81}, ...]
```

The docstring is the exact contract. If you train a model, keep the weights in your repo (under 50 MB) and load them
in `detect()`, so it runs offline on our machine. It must handle 50 photos in under 30 minutes on a CPU.

## Part B: the restock list (required)

Write `restock(detections_by_image, planogram)` in `shelf/restock.py`. It places each gap on its shelf and section
and returns lines like `"Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits"`. The docstring gives the exact rules.

Write **your own tests** in `tests/` for the cases you found tricky. We read them.

## Licences (all free for this assignment)

- Ultralytics YOLO: **AGPL-3.0**. Fine for a student assignment; a company would need a commercial licence or would
  have to publish its code.
- torchvision: **BSD-3-Clause**. Free to use, including in products.
- numpy, Pillow, pytest: permissive open-source licences.

Say in `RESEARCH.md` which licence your choice has and what it would mean for Nimbus Mart.

## Deliverables

1. A **public GitHub repository** with your code, your tests, `RESEARCH.md`, and this README with the "Your notes"
   section filled in.
2. A **video of at most 5 minutes** (screen and voice): run your code on a few photos, show the restock list, and
   explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google Drive.

Use the submit link in your invitation email to send us both links before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 50 new photos made for you: detect runs (5), mAP@0.5 (20), gap count per shelf (10), restock list from true boxes (5), restock list from your own detections (10). Scored in steps, so partial work earns partial points | 50 |
| `RESEARCH.md` | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |
| Level 3 bonus | +10 |

AI tools (ChatGPT, Copilot and others) are allowed. Be honest about how you used them: it counts. Working code you
understand beats clever code you can't explain. Good luck.

## Your notes — how this solution works

### Solution overview

`detect()` (in `shelf/detector.py`) is a **classical computer-vision pipeline** using only numpy and Pillow:

1. **Plank lines.** Every shelf's pack baseline (the top of the board plank the packs stand on) is a full-width
   colour transition. The generator places these baselines on an arithmetic grid (equal spacing 112–157 px, the
   last one at y = 458–462). We find strong horizontal edge clusters and fit the best-matching grid, which detects
   the shelf bands exactly on all 300 generated photos.
2. **Back reference.** Rows just above the pack zone are always pure shelf back (packs are at most 87 px tall but
   the level is at least 101 px), so the per-column back colour is measurable and doubles as a per-column
   illumination estimate.
3. **Pack columns.** A column holds a pack when the *mean colour* of its 19-row base zone (above the price tags)
   deviates from its back colour. Averaging suppresses the sensor noise, which otherwise dominates on dark backs.
4. **Facings.** Pack columns are grouped into facings and split at valleys of the deviation signal; faces that are
   several same-product facings glued together are re-split by nominal width.
5. **Classification.** Each facing is labelled by a majority vote of its pixels' *chromaticity* (R,G over R+G+B),
   which is invariant to the multiplicative lighting (gradient, shadow, global brightness). Noodles (red body with
   yellow diagonal stripes) gets a width-aware tie-break.
6. **Gaps.** Runs of back columns at the base hold n = (run_w − s)/(w + s) empty facings of the neighbouring
   section's product; each gap gets the product's nominal box, bottom-aligned on the plank line, so adjacent gaps
   stay separate.

`restock()` (in `shelf/restock.py`) maps each confident gap (score ≥ 0.5) to its shelf and section by the centre
of its box, counts per section, and formats the lines in planogram order. Feeding the true boxes from
`labels.json` reproduces `restock.txt` exactly (tested in `tests/test_restock_groundtruth.py`).

### How to run (Windows, Python 3.10+)

```bat
:: 1. generate your personal dataset (about 30 seconds)
python data\generate.py --me your.email@example.com

:: 2. install dependencies
pip install -r requirements.txt

:: 3. run the tests (10 tests)
python -m pytest -v

:: 4. run detection on one photo
python -c "from shelf import detect; print(detect(r'data\shelves\images\shelf_0001.jpg'))"

:: 5. build the restock list for all photos
python tools\make_restock.py

:: 6. evaluate on the 50 held-out photos (images 251-300)
python tools\eval.py 50

:: 7. evaluate on the first 50 training photos
python tools\eval.py 50 --start 0
```

The alternative YOLOv8n approach (for the research comparison) is trained and evaluated with:

```bat
python tools\train_yolo.py --epochs 30
python tools\eval_yolo.py 50
```

It needs `ultralytics` (not in `requirements.txt`, because the shipped detector must run
with the light dependencies only; see RESEARCH.md).

### Measured performance (classical detector)

Measured on this machine (Python 3.10, Windows, CPU-only) on the 50 held-out photos
(`shelf_0251`–`shelf_0300`), evaluation script `tools/eval.py`:

- **mAP@0.5 over the seven classes: 0.981**
- gap detection precision 0.96 / recall 0.96; per-class precision between 0.95 and 1.00
- gap count per shelf correct on 98.3% of shelves
- inference time about 110 ms per photo (50 photos in about 5.5 s; budget is 30 minutes)

The full per-class table and the comparison with the YOLO approach are in `RESEARCH.md`.

### What was hard

- Sensor noise against dark shelf backs triggered per-pixel "differs from back" tests; solved by
  deciding per *column mean* over the base zone instead of per pixel.
- Adjacent packs of the same product are only 5–10 px apart and edge blur bridges them; solved with
  valley-splitting on the column-deviation signal plus nominal-width re-splitting.
- Noodles' yellow diagonal stripes split its pixels between two catalogue colours; solved with a
  width-aware tie-break in the classifier.

### What I would improve with more time

- Whole-empty-section inference (a shelf face with no packs at all) is still width-fit based; using
  the planogram's shelf pitch would make it exact.
- The gap x-position comes from the fitted spacing rather than direct evidence; a sub-pixel edge
  fit around each gap would tighten IoU further.
- A small `torchvision` Faster R-CNN (BSD-3 licence) would make a fair commercial-licence comparison.

### AI tools

I used Kiro (an AI coding agent) throughout, and I am being transparent about that per the assignment's AI note
requirement. Concretely: repository analysis and the research comparison structure; implementation of the
restock bookkeeping and the classical detector (plank-grid fitting, chromaticity classification, gap width
fitting) iteratively with me directing the design decisions; the evaluation harness (`tools/eval.py`,
`tools/eval_yolo.py`); debugging sessions where the agent and I traced misclassifications to specific
generator properties (noise on dark backs, Noodles stripes); and drafting this README and RESEARCH.md, which
I reviewed and corrected. Every design decision was validated against the measured metrics above, and I
understand each part of the pipeline: the video demonstrates and explains the plank-grid and
chromaticity-based classification in my own words.
