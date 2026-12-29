"""T17-1. Locked, already consumed 0.16 research replays only."""
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from threading import Event

import cv2 as cv
import numpy as np

from aisle16.baseline import ROOT, inputs
from edge.pilot import frames
from .temporal import Pulls, Surface, operating_metrics

HERE = Path(__file__).resolve().parent
CASES = {"merl1":(130,"-fixed.csv"), "merl10":(125,"-windows.csv")}
BASE = HERE.parent/"evidence16"/"automatic"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(model):
    relevant = [*HERE.glob("temporal*.py"), HERE/"TEMPORAL.md", model,
                HERE.parent/"edge"/"pilot_features.py", HERE.parent/"edge"/"pilot.py",
                HERE.parent/"aisle16"/"baseline.py"]
    for name,(_,suffix) in CASES.items():
        relevant.extend((ROOT/(name+suffix), ROOT/(name+"-zones.json"),
                         BASE/(name+".json")))
    return dict(files={p.name:digest(p) for p in relevant}, rate=10, start=.5,
                versions=[platform.python_version(), np.__version__, cv.__version__],
                ends={k:v[0] for k,v in CASES.items()}, research_only=True)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def replay(path, shelves, model, start, end, stop=None):
    started = time.perf_counter()
    stop = stop or Event()
    detector = None
    count = 0
    for t, im, _ in frames(path, stop, 10, 1800):
        if t < start:
            continue
        if t >= end:
            break
        if detector is None:
            detector = Pulls(Surface(im, shelves))
        detector.step(t, im)
        count += 1
    if stop.is_set():
        raise InterruptedError("Replay cancelled")
    if count < round((end-start)*10)-1:
        raise ValueError("Incomplete camera session")
    proposals = detector.finalize(model)
    return dict(proposals=proposals, samples=count, elapsed_s=time.perf_counter()-started,
                alerts_enabled=False, commercial_release=False)


def run(media, model, out):
    cv.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    receipt = freeze(model)
    write(out/"freeze.json", receipt)
    with np.load(model, allow_pickle=False) as z:
        weights = {key:z[key] for key in z.files}
    for name,(end,_) in CASES.items():
        path, zones = inputs(media,name)
        r = replay(path, [z["box"] for z in zones], weights, .5, end)
        r["source_sha256"] = digest(path)
        write(out/(name+".json"), r)
        print(name, r["samples"], len(r["proposals"]), r["elapsed_s"], flush=True)
    if freeze(model) != receipt:
        raise ValueError("Source changed during replay")
    write(out/"predictions.json", {k:digest(out/(k+".json")) for k in CASES})


def score(model, root):
    if json.loads((root/"freeze.json").read_text()) != freeze(model):
        raise ValueError("Frozen experiment differs")
    if json.loads((root/"predictions.json").read_text()) != {
            k:digest(root/(k+".json")) for k in CASES}:
        raise ValueError("Prediction mismatch")
    rows = []
    for name,(end,suffix) in CASES.items():
        old = json.loads((BASE/(name+".json")).read_text())["tracks"]
        preds = json.loads((root/(name+".json")).read_text())["proposals"]
        labels = list(csv.DictReader((ROOT/(name+suffix)).read_text().splitlines()))
        if len(labels)*5 != end:
            raise ValueError("Missing windows")
        for i, rec in enumerate(labels):
            first, last = float(rec["start"]), float(rec["end"])
            if (first,last) != (i*5,(i+1)*5):
                raise ValueError("Window mismatch")
            p = [a for a in preds if first <= a["seconds"] < last]
            row = {key:rec[key] for key in ("case","file","label","start","end")}
            row["v16"] = sum(first<=a["pickup"]["seconds"]<last for a in old)
            row["motion"] = len(p)
            for candidate in ("outgoing","temporal"):
                row[candidate] = sum(a[candidate] for a in p)
            rows.append(row)
    with (root/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {}
    for source in [*CASES,"pooled"]:
        valid = [r for r in rows if r["label"] in {"yes","no"}
                 and (source=="pooled" or r["file"] == source+".mp4")]
        report[source] = {k:operating_metrics([r["label"]=="yes" for r in valid],
                                              [r[k]>0 for r in valid])
                          for k in ("v16","motion","outgoing","temporal")}
    ref = report["pooled"]["v16"]
    if [ref[key] for key in ("tp","fn","fp","tn")] != [6,16,2,25]:
        raise ValueError("Incumbent comparison mismatch")
    report.update(uncertain=2, placement=None, identity=None, staff=None,
                  decision="NO-GO", source="Consumed MERL recordings, engineering only")
    write(root/"summary.json",report)
    print(json.dumps(report))


if __name__ == "__main__":
    {"run":run, "score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
