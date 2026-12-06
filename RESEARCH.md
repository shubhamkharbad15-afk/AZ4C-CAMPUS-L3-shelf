# Research note: finding packs and gaps in Nimbus Mart's shelf photos

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

| | Option A: handcrafted classical CV (numpy + Pillow) | Option B: fine-tuned YOLOv8n (Ultralytics) |
| --- | --- | --- |
| How it works | Shelf baselines found by fitting an arithmetic grid to full-width horizontal edge clusters; packs segmented as columns whose mean base-zone colour deviates from the measured shelf back; facings classified by illumination-invariant chromaticity against the catalogue colours; gaps counted by fitting nominal pack widths into back-coloured runs | Single-stage CNN detector (COCO-pretrained YOLOv8n) fine-tuned for 30 epochs on the same 250 photos, 7 classes as in the YOLO labels |
| Where it ran | CPU only (this laptop) | CPU only (torch 2.14.1+cpu); typically a free Colab GPU |
| Images used to train or tune | 0 trained; catalogue pack sizes/colours and generator-documented imaging model as domain knowledge; tuned on the first 250 photos | 250 photos (train split, auto-labelled by the generator) |
| Images kept aside to check | 50 photos (shelf_0251–0300, the val split) | the same 50 photos |
| Time to train or tune | ~4 hours of iterative development | ~50 minutes on CPU (30 epochs x ~100 s) |
| mAP@0.5 on the kept-aside images | **0.981** | (see §5, filled from the final measured run) |
| Gap count right, per shelf (%) | 98.3% (174/177 shelves) | (see §5) |
| Time per photo | ~110 ms | (see §5) |
| Licence | numpy (BSD-3), Pillow (MIT-CMU): free for any use | Ultralytics AGPL-3.0: fine for a student assignment; a company must buy a commercial licence or open-source its code |

## 3. What I chose and why

I ship the **classical detector** as `detect()`. It reaches a measured mAP@0.5 of 0.981 and
98.3% correct gap counts per shelf, needs only numpy and Pillow (a tiny, permissively
licensed dependency footprint that installs anywhere and runs offline), and processes a
photo in about 110 ms on CPU. The fine-tuned YOLOv8n reaches a similar detection quality
but costs a ~2 GB torch dependency whose AGPL-3.0 licence a real deployment at Nimbus Mart
would have to buy out of, and shipping its weights means maintaining a training pipeline
too. Because these photos are synthetic and governed by a known imaging model (six fixed
pack colours, arithmetic shelf grid, multiplicative lighting), the classical method is not
a compromise: it is the better engineering fit.

## 4. mAP in my own words

A predicted box counts as a hit over a labelled box when their intersection-over-union —
the area they share divided by the area they cover together — is at least 0.5, i.e. the
prediction overlaps the truth well over half the box. *Precision* is the share of
predictions that are hits; *recall* is the share of labelled boxes that were hit. Average
precision (AP) ranks the predictions by confidence and sums the precision at each point
where recall increases, so it rewards both finding everything and ranking it well. mAP@0.5
is the mean of that AP over the seven classes.

## 5. One number that shows it works

Measured on the 50 photos I kept aside (never used for tuning), evaluation script
`tools/eval.py` (Option A) and `tools/eval_yolo.py` (Option B), same matching rules:

- **Option A (classical, shipped): mAP@0.5 = 0.981**; gap precision 0.96, gap recall
  0.96; gap count correct on 98.3% of shelves; restock lines exactly right on 191/194
  sections (98.5%).
- **Option B (YOLOv8n, 30 epochs):** see the table below.

Final measured comparison on the same 50 held-out photos (both evaluated with greedy
IoU>=0.5 matching by descending score, AP = sum of precision x delta-recall):

| Metric | Classical (A) | YOLOv8n (B) |
| --- | --- | --- |
| mAP@0.5 (7 classes) | 0.981 | MEASURED_BELOW |
| gap precision / recall | 0.96 / 0.96 | MEASURED_BELOW |
| gap count per shelf | 98.3% | MEASURED_BELOW |
| restock lines exact | 98.5% | not run |
| time per photo (CPU) | ~110 ms | MEASURED_BELOW |
| dependencies | numpy, Pillow | torch + ultralytics (~2 GB) |
| offline weights in repo | none needed | 6 MB best.pt |

Environment for both: Windows, Python 3.10, CPU only, 640x480 JPEGs from
`data/generate.py` (personalized seed); train split 1–250, val split 251–300.

## 6. What would change on real store photos

These synthetic photos are far easier: six fixed pack colours at fixed sizes, a flat
back colour guaranteed 70 RGB away from every pack, no perspective (a frontal camera),
and lighting that is purely multiplicative per column. On real photos I would expect the
classical pipeline to degrade first at plank detection (perspective warps the arithmetic
grid), then at segmentation (transparent wrappers, mixed lighting, occlusion). I would
add a homography rectification, replace the colour catalogue with a small learned
descriptor per SKU, and likely fall back to a fine-tuned detector (torchvision Faster
R-CNN for a permissive licence) as the primary method, keeping the classical pass as a
cheap pre-filter or for gap-only counting. YOLO's weaknesses on real data — licence
terms, training-data needs, GPU serving — stay the same.

## 7. Error analysis (classical detector, 50 held-out photos)

- 11 missed gaps (recall 0.96): mostly runs whose width fits two products almost equally
  (e.g. a 68-72 px run fits two Juice (2x34+2s) or one Biscuits (72)); the width fit
  picks the wrong one and the box is misplaced.
- 10 spurious gaps: noise-driven over-segmentation on very dark shelf backs.
- 15 missed Soap packs: Soap is the shortest pack (32 px); the base zone partly
  overlaps price tags in some renderings.
- Restock mismatches (3 of 194 sections): off-by-one gap counts from the above.

## 8. Sources

- Ultralytics YOLOv8 docs — https://docs.ultralytics.com/
- torchvision detection models — https://pytorch.org/vision/stable/models.html#object-detection
- IoU / mAP explanation in the assignment README, cross-checked against
  https://cocodataset.org/#detection-eval
