"""Compare point localization on private RetailAction visibility annotations.

    python -m tools.check_visibility annotations.csv before.json after.json new-directory

Each JSON array contains {scene, view, tracks} for both angles. Track points
are [seconds, x, y, width, height] on the normalized padded picture. A row of
annotations selects ONE view. Opposite angles cannot cover a localization miss.
A proposal near two keyframes does not establish continuous object identity.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

PHASES = ("source", "carry", "destination")
FPS = 6  # Original MP4. Compare to the tracker in seconds, not frame indices.
TOLERANCE = 0.1  # Half a 5 Hz tracker interval.
MIN_IOU = 0.2


def annotations(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    if not labels or len({r["scene"] for r in labels}) != len(labels):
        raise ValueError("Expected one annotation per scene.")
    for r in labels:
        if r["pickup"] not in {"yes", "no_observed", "uncertain"} or r["view"] not in {"0", "1"}:
            raise ValueError(f"Unexpected annotation for {r['scene']}")
        targets = {}
        for key in PHASES:
            frame = r[key + "_frame"]
            if not frame:
                continue
            time = int(frame) / FPS
            x, y, x2, y2 = (float(r[key + "_" + k]) for k in ("x1", "y1", "x2", "y2"))
            if not (0 <= x < x2 <= 1 and 0 <= y < y2 <= 1 and
                    0 <= int(frame) < int(r["frames"]) and abs(time - float(r[key + "_s"])) < .001):
                raise ValueError(f"Invalid {key} reference for {r['scene']}")
            targets[key] = (time, (x, y, x2, y2))
        if r["pickup"] == "yes" and not {"source", "carry"} <= targets.keys():
            raise ValueError(f"Missing pickup reference for {r['scene']}")
        # Non-overlapping time windows ensure each match uses distinct, ordered samples.
        times = [t for t, _ in targets.values()]
        if any(b - a <= 2 * TOLERANCE for a, b in zip(times, times[1:])):
            raise ValueError(f"Ambiguous keyframe order in {r['scene']}")
        r["targets"] = targets
    return labels


def read_views(path):
    result = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig")):
        key = (str(row["scene"]).removeprefix("scene-"), int(row["view"]))
        if key in result or key[1] not in (0, 1) or not isinstance(row["tracks"], list):
            raise ValueError(f"Duplicate or invalid view {key} in {path}")
        result[key] = row
    return result


def point_score(ref, point):
    """Return center-in-region and IoU for one time-aligned proposal box."""
    _, x, y, w, h = point
    if not (w > 0 and h > 0 and x >= 0 and y >= 0 and x+w <= 1.0001 and y+h <= 1.0001):
        raise ValueError("Expected normalized top-left xywh proposal coordinates.")
    l, t, r, b = ref
    area = max(0, min(r, x+w) - max(l, x)) * max(0, min(b, y+h) - max(t, y))
    iou = area / (w*h + (r-l)*(b-t) - area)
    return l <= x+w/2 <= r and t <= y+h/2 <= b, iou


def evaluate(label, views):
    scene, view = label["scene"], int(label["view"])
    named = views[scene, view]
    tracks = named["tracks"]
    result = dict(scene=scene, view=view, pickup=label["pickup"], release=label["release"],
                  calibrated=named.get("calibrated", ""), tracks=len(tracks),
                  any_named=int(bool(tracks)), any_either=int(bool(tracks or views[scene, 1-view]["tracks"])))
    hits = {}
    for key in PHASES:
        if key not in label["targets"]:
            result.update({key + suffix: "" for suffix in ("_center", "_best_iou", "_hit")})
            continue
        seconds, box = label["targets"][key]
        hits[key] = set()
        center_seen, best_iou = False, 0.0
        for index, track in enumerate(tracks):
            for p in track["points"]:
                if not math.isfinite(p[0]):
                    raise ValueError(f"Non-finite time in {scene}")
                if abs(p[0] - seconds) > TOLERANCE + 1e-9:
                    continue
                inside, iou = point_score(box, p)
                best_iou = max(best_iou, iou)
                center_seen |= inside
                if inside and iou >= MIN_IOU:
                    hits[key].add(index)
        result[key + "_center"] = int(center_seen)
        result[key + "_best_iou"] = round(best_iou, 4)
        result[key + "_hit"] = int(bool(hits[key]))
    # Intersect proposal indices within one view. Never splice different tracks.
    same = hits.get("source", set()) & hits.get("carry", set())
    result["same_track"] = int(bool(same)) if label["pickup"] == "yes" else ""
    result["through_shelf"] = ""
    result["through_shelf_with_hint"] = ""
    if label["release"] == "shelf" and label["pickup"] == "yes":
        placed = same & hits["destination"]
        result["through_shelf"] = int(bool(placed))
        result["through_shelf_with_hint"] = int(any(tracks[i].get("state") == "shelf" for i in placed))
    return result


def summarize(rows):
    summary = {}
    for group in ("yes", "no_observed", "uncertain"):
        subset = [r for r in rows if r["pickup"] == group]
        summary[group] = dict(scenes=len(subset), any_named=sum(r["any_named"] for r in subset),
                              any_either=sum(r["any_either"] for r in subset),
                              proposals_named=sum(r["tracks"] for r in subset))
    positive = [r for r in rows if r["pickup"] == "yes"]
    loc = {"scenes": len(positive)}
    for key in ("source", "carry"):
        for suffix in ("_center", "_hit"):
            loc[key + suffix] = sum(r[key + suffix] for r in positive)
        loc[key + "_mean_best_iou"] = (round(sum(r[key + "_best_iou"] for r in positive) /
                                                   len(positive), 4) if positive else None)
    loc["both_any_tracks"] = sum(r["source_hit"] and r["carry_hit"] for r in positive)
    loc["both_same_track"] = sum(r["same_track"] for r in positive)
    summary["visible_pickups"] = loc
    placed = [r for r in positive if r["release"] == "shelf"]
    summary["visible_shelf_placements"] = dict(
        scenes=len(placed), destination_hit=sum(r["destination_hit"] for r in placed),
        all_three_same_track=sum(r["through_shelf"] for r in placed),
        all_three_with_shelf_hint=sum(r["through_shelf_with_hint"] for r in placed))
    return summary


def run(labels_path, before_path, after_path, out):
    labels = annotations(labels_path)
    before, after = read_views(before_path), read_views(after_path)
    needed = {(r["scene"], angle) for r in labels for angle in (0, 1)}
    if before.keys() != after.keys() or not needed <= before.keys():
        raise ValueError("Supply matching view sets including both views of every annotated scene.")
    summary = dict(reference_fps=FPS, tolerance_seconds=TOLERANCE, min_iou=MIN_IOU,
                   center_inside_required=True, release_counts=dict(Counter(r["release"] for r in labels)))
    ledger = []
    for name, views in (("before", before), ("after", after)):
        rows = [evaluate(r, views) for r in labels]
        summary[name] = summarize(rows)
        ledger.extend(dict(version=name, **row) for row in rows)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "visibility.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("annotations", "before", "after", "new_directory"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.annotations, args.before, args.after, args.new_directory)
