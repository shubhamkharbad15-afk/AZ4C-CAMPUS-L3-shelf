"""Approach B for the research comparison: fine-tune YOLOv8n on the same 250/50 split.

    python tools/train_yolo.py --epochs 40

Writes runs/detect/train*/weights/best.pt. CPU-only is slow (~1-2 h for 40 epochs);
the point is a reproducible measured comparison, not leaderboard numbers.
"""
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "shelves" / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    model = YOLO("yolov8n.pt")                # downloads once, cached in the user dir
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        project=str(ROOT / "runs"),
        name="yolov8n_shelf",
        exist_ok=True,
        seed=0,
        workers=0,
        verbose=True,
    )
    print("done; weights at runs/yolov8n_shelf/weights/best.pt")


if __name__ == "__main__":
    sys.exit(main())
