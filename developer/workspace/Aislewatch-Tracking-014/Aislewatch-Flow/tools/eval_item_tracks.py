"""Evaluate untagged pickup *proposals* on the paired RetailAction videos.

    python -m tools.eval_item_tracks Aislewatch-Video-Edition.zip new-results

No network, person associations, model fitting or camera access. The
persistent_either column is the earlier weak rule, for comparison. Run
tools.train_shelf_evidence on these outputs for the new cross-fitted results. Manual zones
were estimated from the first frame before running the tracker. All 171 pairs
stay in the ledger. The core comparison requires synchronized views and shelf
calibration in both. The activity control uses the shipped full-frame detector.
The labels describe shelf actions at scene level only. They cannot validate
an individual product match, destination, basket placement or a payment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile

import cv2
import numpy as np

from edge import item_fusion, item_tracks, vision, reacquire, shelf_evidence

ZONES = Path(__file__).with_name("retail-zones.json")
ARCHIVE = "7163b961a30ba7af87086fb89e06e49dde47a2266b65ce05f781aaa4a334d251"
LABELS = {(): "no labeled shelf action", ("take",): "take", ("put",): "put",
          ("put", "take"): "take and put"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(z, root, folder, entry, zones):
    code = entry["recording"].split("-")[-1]
    rank = int(entry["view"])
    expected = f"Videos/test/{code}/rank{rank}_video.mp4"
    if rank not in (0, 1) or entry["path"] != expected:
        raise ValueError("Unexpected camera path.")
    data = z.read(root + expected)
    sha = hashlib.sha256(data).hexdigest()
    if sha != entry["packaged_sha256"]:
        raise ValueError("The video differs from the reference inventory.")
    shelves = zones[code][rank]
    tracker = item_tracks.Tracker(shelves=shelves, basket=None) if shelves else None
    activity = vision.Detector([0, 0, 1, 1], 50)
    samples, triggered = 0, False
    file = folder / f"{code}_{rank}.mp4"
    file.write_bytes(data)
    try:
        for i, raw in enumerate(vision._frames(str(file), False, Event())):
            if tracker is not None:
                tracker.step(raw, i)
            if activity.step(vision._pixels(raw), i) is not None:
                triggered = True
            samples += 1
    finally:
        file.unlink(missing_ok=True)
    if samples < 1 or abs(samples - float(entry['duration_s']) * vision.FPS) > 1:
        raise ValueError(f"Unexpected frame count in {code} view {rank}.")
    triggered = triggered or activity.finish() is not None
    tracks = tracker.finish() if tracker is not None else []
    fallback = bool(tracker and not tracks and tracker.shelf_change())
    row = dict(scene="scene-" + code, view=rank, calibrated=int(bool(shelves)),
               shelf_check=int(fallback) if shelves else "",
               zones=len(shelves), seconds=entry["duration_s"], samples=samples,
               proposed=int(bool(tracks)) if shelves else "",
               track_count=len(tracks) if shelves else "",
               shelf_hints=sum(t["state"] == "shelf" for t in tracks) if shelves else "",
               unresolved=sum(t["state"] == "open" for t in tracks) if shelves else "",
               activity=int(triggered), sha256=sha)
    useful = tracker and not tracker.interrupted and 10<=samples<=50
    desc = tracker.evidence.vector() if useful else None
    row["interrupted"] = int(bool(tracker and tracker.interrupted))
    row["recovered"] = sum(any(b[0]-a[0]>.21 for a,b in zip(t["points"], t["points"][1:])) for t in tracks)
    raw_features = None if desc is None else [desc.tolist(), tracker.evidence.best]
    return code, row, tracks, raw_features


def scenes(z, root, grouped, index, zones):
    for code, cams in sorted(grouped.items()):
        (a, ta), (b, tb) = sorted(cams, key=lambda pair: pair[0]["view"])
        if (a["view"], b["view"]) != (0, 1):
            raise ValueError("Each scene must have one recording per view.")
        meta = json.loads(z.read(root + f"Videos/test/{code}/metadata.json"))["content"]
        labels = tuple(sorted({x["label"] for x in meta["labels"]["action"]}))
        times = [meta["action_cam"][f"rank{n}"]["frame_timestamps"] for n in (0, 1)]
        sync = (bool(times[0]) and times[0] == times[1]
                and all(len(times[n]) == int(index[code, n]["frames"]) for n in (0, 1)))
        if any(sync != (index[code, n]["group"] == "matched") for n in (0, 1)):
            raise ValueError(f"Timestamp status changed for {code}.")
        count = a["calibrated"] + b["calibrated"]
        eligible = sync and count == 2
        common = bool(set(zones[code][0]).intersection(zones[code][1]))
        fuse = eligible and common
        fused = item_fusion.fuse([ta, tb]) if fuse else []
        if any(r["verified"] or not r["review_required"] for r in fused):
            raise RuntimeError("An unverified association must remain under review.")
        yield dict(scene="scene-" + code, action=LABELS[labels], take=int("take" in labels),
                   synchronized=int(sync), calibrated_views=count, paired_test=int(eligible),
                   view0=a["proposed"], view1=b["proposed"],
                   persistent_either=int(bool(ta or tb or a["shelf_check"] or b["shelf_check"])) if count else "",
                   either=int(bool(ta or tb)) if count else "",
                   disagree=int(bool(ta) != bool(tb)) if eligible else "",
                   both=int(bool(ta and tb)) if eligible else "",
                   activity_either=int(a["activity"] or b["activity"]),
                   tracks=len(ta) + len(tb) if count else "",
                   shelf_hints=sum(t["state"] == "shelf" for t in ta + tb) if count else "",
                   fusion_test=int(fuse),
                   linked_groups=sum(len(g["members"]) > 1 for g in fused) if fuse else "")


def report(rows):
    def counts(group):
        fields = ("either", "persistent_either", "activity_either", "tracks", "shelf_hints", "disagree", "both",
                  "fusion_test", "linked_groups")
        return dict(n=len(group), **{key: sum(r[key] for r in group if r[key] != "")
                                     for key in fields if all(r[key] != "" for r in group)
                                     or key in ("fusion_test", "linked_groups")})
    return dict(overall=counts(rows),
                by_pickup={name: counts([r for r in rows if r["take"] == flag])
                           for name, flag in [("take", 1), ("no_take_label", 0)]},
                by_action={name: counts([r for r in rows if r["action"] == name])
                           for name in LABELS.values()})


def run(video_zip, out, workers=3):
    cv2.setNumThreads(1)
    if digest(video_zip) != ARCHIVE:
        raise ValueError("Use the original Aislewatch Video Edition archive.")
    zones = json.loads(ZONES.read_text(encoding="utf8"))
    sources = [Path(__file__), ZONES, Path(item_tracks.__file__),
               Path(item_fusion.__file__), Path(vision.__file__), Path(reacquire.__file__),
               Path(shelf_evidence.__file__)]
    hashes = {p.name: digest(p) for p in sources}
    out.mkdir(exist_ok=False, parents=True)
    features, traces = {}, []
    with ZipFile(video_zip) as z, TemporaryDirectory() as folder:
        suffix = "Test-Results/Video-Index.csv"
        key = next(n for n in z.namelist() if n.endswith(suffix))
        root = key[:-len(suffix)]
        entries = [r for r in csv.DictReader(io.StringIO(z.read(key).decode("utf-8-sig")))
                   if r["dataset"] == "RetailAction"]
        index = {(r["recording"].split("-")[-1], int(r["view"])): r for r in entries}
        if (len(zones) != 171 or len(index) != len(entries) or
                set(index) != {(s, n) for s in zones for n in (0, 1)}):
            raise ValueError("Incomplete store inventory or calibration set.")
        grouped, views = defaultdict(list), []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def one(r):
                return analyze(z, root, Path(folder), r, zones)
            for code, row, tracks, data in pool.map(one, entries):
                features[f"{code}_{row['view']}"] = data
                traces.append(dict(scene=row['scene'], view=row['view'], tracks=[
                    {k:v for k,v in t.items() if k!="signature"} for t in tracks]))
                views.append(row)
                grouped[code].append((row, tracks))
                if len(views) % 50 == 0:
                    print("Decoded", len(views), flush=True)
        pairs = list(scenes(z, root, grouped, index, zones))
    if any(digest(p) != hashes[p.name] for p in sources):
        raise RuntimeError("Source changed during evaluation. Rerun with a frozen build.")
    summary = dict(
        scope="Scene-level pickup proposal coverage. Item and destination correctness unknown.",
        settings="Unseeded local tracking. No wrist model or basket. Full-frame activity control at 50.",
        archive_sha256=ARCHIVE, source_sha256=hashes, python=platform.python_version(),
        numpy=np.__version__, opencv=cv2.__version__, fps=vision.FPS,
        views=len(views), calibrated_views=sum(r["calibrated"] for r in views),
        views_proposing=sum(r["proposed"] == 1 for r in views),
        scenes=len(pairs), scenes_by_calibrated_views=dict(Counter(r["calibrated_views"] for r in pairs)),
        synchronized=sum(r["synchronized"] for r in pairs),
        synchronized_both_calibrated=report([r for r in pairs if r["paired_test"]]),
        at_least_one_calibrated=report([r for r in pairs if r["calibrated_views"]]))
    (out / "tracks.json").write_text(json.dumps(traces,allow_nan=False), encoding="utf8")
    (out / "features.json").write_text(json.dumps(features,allow_nan=False), encoding="utf8")
    save(out / "item-views.csv", views)
    save(out / "item-scenes.csv", pairs)
    (out / "item-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video_zip", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    a = p.parse_args()
    run(a.video_zip, a.output, a.workers)
