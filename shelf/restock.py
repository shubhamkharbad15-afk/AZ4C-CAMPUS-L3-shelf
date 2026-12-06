"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations

MIN_SCORE = 0.5


def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines: list[str] = []
    for name, plan in planogram.items():
        # Count gaps per (shelf, section) using the centre of each gap box.
        counts: dict[tuple, int] = {}
        for det in detections_by_image.get(name, []):
            if det.get("label") != "gap" or det.get("score", 1) < MIN_SCORE:
                continue
            x1, y1, x2, y2 = det["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            for shelf in plan["shelves"]:
                if shelf["y1"] <= cy < shelf["y2"]:
                    for sec in shelf["sections"]:
                        if sec["x1"] <= cx < sec["x2"]:
                            key = (shelf["shelf"], sec["x1"], sec["x2"], sec["product"])
                            counts[key] = counts.get(key, 0) + 1
                    break
        # Emit: shelves top-to-bottom (they are already numbered from the top), sections left to right.
        for key in sorted(counts):
            shelf_nr, _, _, product = key
            n = counts[key]
            lines.append(f"{plan['location']}, shelf {shelf_nr}: "
                         f"{n} gap{'s' if n != 1 else ''}, restock {product}")
    return lines
