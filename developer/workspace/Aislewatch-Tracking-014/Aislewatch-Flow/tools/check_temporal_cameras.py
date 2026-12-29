"""Compare released lab-only review models on unmatched tasks.

python -m tools.check_temporal_cameras Aislewatch-Video-Edition.zip new-output [file1.mp4 file2.mp4]
Scores describe queue volume and agreement. There are no verified destination outcomes.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import islice
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile

from edge import interaction_ml as motion, temporal, vision
from tools.train_paths import digest
from tools.view_policy import save, table

ARCHIVE = "7163b961a30ba7af87086fb89e06e49dde47a2266b65ce05f781aaa4a334d251"


def sample(frames):
    d = temporal.Review()
    count = 0
    for i, raw in enumerate(frames):
        d.step(raw, i)
        count += 1
    row = dict(samples=count, status="short", motion_012="", temporal="",
               motion_012_margin="", temporal_margin="")
    if count >= motion.MIN_FRAMES:
        base = motion.Review()
        base.tiles = d.tiles
        row.update(status="scored", motion_012=int(base.finish() is not None),
                   temporal=int(d.finish() is not None), motion_012_margin=round(base.score, 8),
                   temporal_margin=round(d.score, 8))
    return row


def views(archive, jobs):
    """Replay the exact Video Edition offline, keeping each file only while scoring."""
    if digest(archive) != ARCHIVE:
        raise ValueError("Expected the original Aislewatch Video Edition archive.")
    with ZipFile(archive) as z, TemporaryDirectory() as td:
        root = "Aislewatch-Video-Edition/"
        index = z.read(root+"Test-Results/Video-Index.csv").decode("utf-8-sig")
        rows = [r for r in csv.DictReader(io.StringIO(index)) if r["dataset"] == "RetailAction"]

        def one(pair):
            n, entry = pair
            video = z.read(root + entry["path"])
            sha = hashlib.sha256(video).hexdigest()
            if sha != entry["packaged_sha256"]:
                raise ValueError("Unexpected video hash.")
            path = Path(td) / f"{n}.mp4"
            path.write_bytes(video)
            try:
                values = sample(vision._frames(str(path), False, Event()))
            finally:
                path.unlink(missing_ok=True)
            scene = entry["recording"]
            code = scene.split("-")[-1]
            cameras = json.loads(z.read(root+f"Videos/test/{code}/metadata.json"))["content"]["action_cam"]
            a, b = (cameras[key]["frame_timestamps"] for key in ("rank0", "rank1"))
            return dict(scene=scene, view=entry["view"], action=entry["description"],
                        synchronized=int(bool(a) and a == b), sha256=sha, **values)

        with ThreadPoolExecutor(jobs) as pool:
            result = []
            for row in pool.map(one, enumerate(rows)):
                result.append(row)
                if len(result) % 80 == 0:
                    print("Decoded", len(result), flush=True)
            return result


def pairs(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scene"]].append(row)
    for scene, group in grouped.items():
        a, b = sorted(group, key=lambda r: r["view"])
        both = a["status"] == b["status"] == "scored"
        result = dict(scene=scene, synchronized=a["synchronized"], action=a["action"],
                      eligible=int(both))
        for model in ("motion_012", "temporal"):
            left, right = a[model], b[model]
            result[model+"_view0"] = left
            result[model+"_view1"] = right
            result[model+"_either"] = max(left, right) if both else ""
            result[model+"_both"] = min(left, right) if both else ""
            result[model+"_disagree"] = int(left != right) if both else ""
        yield result


def tally(data):
    return dict(n=len(data), **{m: {k: sum(r[m+"_"+k] for r in data)
                                  for k in ("either", "both", "disagree")}
                               for m in ("motion_012", "temporal")})


def windows(path, seconds):
    sha = digest(path)
    stream = iter(vision._frames(str(path.resolve(strict=True)), False, Event()))
    t = 0
    while True:
        result = sample(islice(stream, seconds * vision.FPS))
        if not result["samples"]:
            break
        name = path.name
        if name[0] in "=+-@\r\n\t":
            name = "'" + name
        yield dict(file=name, sha256=sha, start_s=t, window_s=seconds, **result)
        t += seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("extra", type=Path, nargs="*")
    p.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    rows = views(args.zip, args.jobs)
    scenes = list(pairs(rows))
    table(out/"camera-views.csv", rows)
    table(out/"camera-scenes.csv", scenes)
    scored = [r for r in rows if r["status"] == "scored"]
    eligible = [s for s in scenes if s["eligible"]]
    report = dict(temporal_sha256=digest(temporal.MODEL), motion_sha256=digest(motion.MODEL),
                  policy_sha256=digest(motion.POLICY), decoded=len(rows), scored=len(scored),
                  flagged={m:sum(r[m] for r in scored) for m in ("motion_012", "temporal")},
                  all_eligible=tally(eligible), synchronized=tally([s for s in eligible if s["synchronized"]]),
                  interpretation="Review volume and agreement only. No destination or theft labels.")
    if args.extra:
        public = [r for s in (10, 5) for path in args.extra for r in windows(path, s)]
        if public:
            table(out/"camera-windows.csv", public)
    save(out/"cameras.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
