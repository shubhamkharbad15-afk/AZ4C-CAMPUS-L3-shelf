"""End-to-end: detect() -> restock() on real photos should match the ground-truth list
closely (this mirrors the hidden check 'restock list from your own detections')."""
import json
from pathlib import Path

import pytest

from shelf import detect, restock

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


@pytest.fixture(scope="module")
def e2e():
    if not (DATA / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    plan = json.loads((DATA / "planogram.json").read_text())
    exp = (DATA / "restock.txt").read_text().splitlines()
    names = list(plan)[:10]
    dets = {n: detect(DATA / "images" / n) for n in names}
    return plan, names, dets, exp


def test_restock_from_own_detections_mostly_right(e2e):
    plan, names, dets, exp = e2e
    got = set(restock(dets, {n: plan[n] for n in names}))
    locmap = {plan[n]["location"] for n in names}
    expv = {l for l in exp if l.rsplit(", shelf", 1)[0] in locmap}
    # every photo should produce a usable list; at most a few sections off
    missing = expv - got
    assert len(missing) <= max(1, len(expv) // 5), sorted(missing)
    extra = got - expv
    assert len(extra) <= max(1, len(expv) // 5), sorted(extra)
    assert len(got & expv) >= 0.7 * len(expv)


def test_detect_invalid_path_raises(e2e):
    with pytest.raises(FileNotFoundError):
        detect("no_such_file.jpg")
