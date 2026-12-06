"""Detector tests: output format, geometry, determinism, and gap behaviour on real photos."""
import json
from pathlib import Path

import pytest

from shelf import CLASSES, detect

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


@pytest.fixture(scope="module")
def names():
    return [f"shelf_{i:04d}.jpg" for i in (1, 51, 101, 151, 201, 251)]


@pytest.fixture(scope="module")
def names():
    return [f"shelf_{i:04d}.jpg" for i in (1, 51, 101, 151, 201, 251)]


def test_output_format_and_geometry(names):
    for n in names:
        for d in detect(DATA / "images" / n):
            x1, y1, x2, y2 = d["box"]
            assert d["label"] in CLASSES
            assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
            assert 0.0 <= d["score"] <= 1.0


def test_gap_boxes_use_nominal_width(names):
    for n in names:
        for d in detect(DATA / "images" / n):
            if d["label"] == "gap":
                w = d["box"][2] - d["box"][0]
                h = d["box"][3] - d["box"][1]
                assert (w, h) in {(72, 46), (56, 84), (34, 78), (46, 32), (60, 58), (46, 66)}, \
                    (n, d["box"])


def test_determinism(names):
    for n in names[:2]:
        a = detect(DATA / "images" / n)
        b = detect(DATA / "images" / n)
        assert a == b


def test_gap_boxes_do_not_overlap(names):
    """Two adjacent gaps are two boxes; they must not cover each other."""
    for n in names:
        gaps = [d for d in detect(DATA / "images" / n) if d["label"] == "gap" and d["score"] >= 0.5]
        for i, g1 in enumerate(gaps):
            for g2 in gaps[i + 1:]:
                ox = max(0, min(g1["box"][2], g2["box"][2]) - max(g1["box"][0], g2["box"][0]))
                oy = max(0, min(g1["box"][3], g2["box"][3]) - max(g1["box"][1], g2["box"][1]))
                area = (g1["box"][2] - g1["box"][0]) * (g1["box"][3] - g1["box"][1])
                assert ox * oy < 0.5 * area, (n, g1["box"], g2["box"])
