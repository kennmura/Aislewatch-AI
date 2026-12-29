"""Compare edge contact to the frozen diagnostic. Uses only exposed research clips."""
from pathlib import Path
import csv
import json
import sys
import time
import threading
import cv2 as cv
import numpy as np
from edge.pilot import frames
from ..temporal_eval import digest, freeze, CASES, inputs, write, ROOT, BASE
from ..temporal import operating_metrics
from . import Strip


def fingerprint(model):
    receipt = freeze(model)
    folder = Path(__file__).parent
    receipt["contact"] = {p.name:digest(p) for p in sorted(folder.glob("*.*"))}
    return receipt


def run(media, model, out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False, parents=True)
    receipt = fingerprint(model)
    write(out/"freeze.json", receipt)
    with np.load(model,allow_pickle=False) as z:
        bank = {k:z[k] for k in z.files}
    for key,(end,_) in CASES.items():
        began = time.perf_counter()
        path, zones = inputs(media, key)
        strip = None
        for t,im,_ in frames(path, threading.Event(), 10, 1800):
            if t < .5:
                continue
            if t >= end:
                break
            if strip is None:
                strip = Strip(im, [z["box"] for z in zones])
            strip.step(t,im)
        if len(strip.clock) != (end-.5)*10:
            raise ValueError("Dropped frames")
        proposals = strip.propose(bank)
        result = dict(source_sha256=digest(path), proposals=proposals,
                      samples=len(strip.clock), elapsed_s=time.perf_counter()-began,
                      alerts_enabled=False, commercial_release=False)
        write(out/(key+".json"), result)
        print(key,len(proposals),result["elapsed_s"],flush=True)
    if fingerprint(model) != receipt:
        raise ValueError("Model or code changed")
    write(out/"predictions.json", {k:digest(out/(k+".json")) for k in CASES})


def score(model, root):
    if json.loads((root/"freeze.json").read_text()) != fingerprint(model):
        raise ValueError("Frozen inputs differ")
    if json.loads((root/"predictions.json").read_text()) != {
            k:digest(root/(k+".json")) for k in CASES}:
        raise ValueError("Predictions changed")
    records = []
    for key,(end,suffix) in CASES.items():
        path = root/(key+".json")
        proposed = json.loads(path.read_text())["proposals"]
        incumbent = json.loads((BASE/path.name).read_text())["tracks"]
        labels = list(csv.DictReader((ROOT/(key+suffix)).read_text().splitlines()))
        if len(labels) != end//5:
            raise ValueError("Missing windows")
        for i,label in enumerate(labels):
            a,b = float(label["start"]),float(label["end"])
            if (a,b) != (i*5,(i+1)*5):
                raise ValueError("Window shifts")
            row = {k:label[k] for k in ("case","file","label","start","end")}
            row["v16"] = sum(a <= t["pickup"]["seconds"] < b for t in incumbent)
            in_window = [p for p in proposed if a <= p["seconds"] < b]
            row["motion"] = len(in_window)
            for name in ("temporal","outgoing"):
                row[name] = sum(p[name] for p in in_window)
            records.append(row)
    with (root/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {}
    for key in [*CASES,"pooled"]:
        valid = [r for r in records if r["label"] in {"yes","no"}
                  and (key=="pooled" or r["file"]==key+".mp4")]
        report[key] = {k:operating_metrics([r["label"]=="yes" for r in valid],
                                            [r[k]>0 for r in valid])
                       for k in ("v16","motion","outgoing","temporal")}
    report.update(status="NO-GO", research_only=True, staff=None, identity=None,
                  placement=None, uncertain=len(records)-len(valid))
    write(root/"summary.json",report)
    print(json.dumps(report))


if __name__ == "__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
