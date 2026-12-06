"""End-to-end: run detect() on the generated photos, build the restock list with the
planogram, and print it. Optionally saves it to a file.

    python tools/make_restock.py [--out restock_predicted.txt] [--limit 50]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shelf import detect, restock  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(plan)[:args.limit]
    detections = {n: detect(DATA / "images" / n) for n in names}
    lines = restock(detections, plan)
    print("\n".join(lines))
    print(f"\n[{len(lines)} restock lines for {len(names)} photos]")
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n")
        print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
