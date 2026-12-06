"""Feeding the TRUE boxes (labels.json) as detections must reproduce data/shelves/restock.txt exactly.

This checks Part B in isolation: assignment, counting, wording and ordering.
"""
import json
from pathlib import Path

import pytest

from shelf import restock

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


@pytest.fixture(scope="module")
def groundtruth():
    if not (DATA / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    expected = (DATA / "restock.txt").read_text().splitlines()
    return labels, plan, expected


def _as_detections(labels: dict, name: str) -> list[dict]:
    """labels.json entries are already in the detect() output format, plus a true score of 1."""
    return [{"label": d["label"], "box": d["box"], "score": 1.0} for d in labels[name]]


def test_restock_from_true_boxes_matches_restock_txt(groundtruth):
    labels, plan, expected = groundtruth
    detections = {name: _as_detections(labels, name) for name in plan}
    got = restock(detections, plan)
    assert got == expected


def test_restock_ignores_low_score_gaps(groundtruth):
    labels, plan, expected = groundtruth
    detections = {name: _as_detections(labels, name) for name in plan}
    # If every gap were reported with score 0.49, nothing may appear.
    for dets in detections.values():
        for d in dets:
            if d["label"] == "gap":
                d["score"] = 0.49
    assert restock(detections, plan) == []


def test_restock_boundary_centre_coordinates():
    # A gap whose centre y is exactly a shelf's y2 belongs to the NEXT shelf (half-open interval).
    plan = {"b.jpg": {"location": "Aisle 9, bay 9", "shelves": [
        {"shelf": 1, "y1": 0, "y2": 100, "sections": [{"x1": 0, "x2": 320, "product": "Tea"}]},
        {"shelf": 2, "y1": 100, "y2": 200, "sections": [{"x1": 0, "x2": 640, "product": "Soap"}]}]}}
    dets = {"b.jpg": [
        {"label": "gap", "box": [100, 0, 150, 200], "score": 0.9},   # centre y = 100 -> shelf 2
        {"label": "gap", "box": [0, 40, 46, 60], "score": 0.9},      # centre x = 23 < 320 -> Tea section
        {"label": "gap", "box": [314, 40, 326, 60], "score": 0.9},  # centre x = 320: NOT in [0,320) -> dropped
    ]}
    assert restock(dets, plan) == ["Aisle 9, bay 9, shelf 1: 1 gap, restock Tea",
                                   "Aisle 9, bay 9, shelf 2: 1 gap, restock Soap"]
