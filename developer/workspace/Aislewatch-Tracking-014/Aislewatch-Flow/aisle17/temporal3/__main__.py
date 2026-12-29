"""Replay both retired overhead recordings using fixed T17-1 and T17-2 proposals."""
import csv
import json
import time
import sys
from pathlib import Path
from threading import Event
import numpy as np
import cv2 as cv
from edge.pilot import frames
from edge.pilot_features import infer
from ..temporal import Surface, operating_metrics
from ..temporal_eval import ROOT, BASE, digest, freeze, inputs, CASES, write
from . import merge, appearance, signature, S,H,W


def receipt(model, first, second):
    data = freeze(model)
    data["foreground"] = {p.name:digest(p) for p in Path(__file__).parent.glob("*.*")}
    for key,folder in [("first",first),("second",second)]:
        outputs = {k:digest(folder/(k+".json")) for k in CASES}
        if json.loads((folder/"predictions.json").read_text()) != outputs:
            raise ValueError("Retired motion predictions differ")
        data[key] = outputs
    return data


def replay(path, shelves, events, bank, end, stop=None):
    stop = stop or Event()
    for event in events:
        event["phases"] = [[],[]]
    count = 0
    for t,im,_ in frames(path,stop,10,1800):
        if t < .5:
            continue
        if t >= end:
            break
        if count == 0:
            surface = Surface(im, shelves)
            base = im.copy()
        count += 1
        size = surface.size
        for e in events:
            before,after = e["begin"]-t,t-e["end"]
            if not (.15 <= before <= .85 or .15 <= after <= .85):
                continue
            col = int(round(e["x"]*(surface.w-1)))
            row = int(surface.lip[col])
            if not row:
                continue
            # Include neighboring product context, using the local shelf front.
            half = int(W*size/S/2)
            roi = np.s_[row:row+int(H*size/S),max(0,col-half):col+half]
            a,b = (cv.resize(v[roi],(W,H),interpolation=cv.INTER_AREA)
                   for v in (im,base))
            e["phases"][int(after>0)].append(appearance(a,b))
            if after>0:
                e["confirmed_at"] = t
    if stop.is_set() or count != (end-.5)*10:
        raise ValueError("Incomplete sequence")
    for event in events:
        a,b = event.pop("phases")
        if not a or not b:
            event.update(score=None,temporal=False,direction=False,uncalibrated=False)
            continue
        v = signature(a,b)
        p = float(infer(bank["trees"],[v])[0,1])
        event.update(score=p, temporal=p>=float(bank["cutoff"]), uncalibrated=p>=.5,
                     direction=bool(np.mean(b,axis=0)[-1] > np.mean(a,axis=0)[-1]))
    return events


def run(media, root, out):
    model, first, second = root/"fit3"/"weights.npz",root/"t1",root/"t2"
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    fixed = receipt(model,first,second)
    write(out/"freeze.json",fixed)
    with np.load(model,allow_pickle=False) as z:
        bank = {k:z[k] for k in z.files}
    for key,(end,_) in CASES.items():
        start = time.perf_counter()
        path,zones = inputs(media,key)
        source_hash = digest(path)
        older = [json.loads((d/(key+".json")).read_text()) for d in (first,second)]
        if any(r["source_sha256"] != source_hash for r in older):
            raise ValueError("Wrong source")
        proposals = merge(*(r["proposals"] for r in older))
        events = replay(path,[z["box"] for z in zones],proposals,bank,end)
        write(out/(key+".json"), dict(proposals=events, elapsed_s=time.perf_counter()-start,
                                      source_sha256=source_hash, alerts_enabled=False))
    if receipt(model,first,second) != fixed:
        raise ValueError("Changed inputs during replay")
    write(out/"predictions.json", {k:digest(out/(k+".json")) for k in CASES})


def score(root,out):
    if json.loads((out/"freeze.json").read_text()) != receipt(
            root/"fit3"/"weights.npz",root/"t1",root/"t2"):
        raise ValueError("Changed frozen inputs")
    if json.loads((out/"predictions.json").read_text()) != {
            k:digest(out/(k+".json")) for k in CASES}:
        raise ValueError("Changed predictions")
    rows = []
    for key,(end,suffix) in CASES.items():
        path = out/(key+".json")
        proposed = json.loads(path.read_text())["proposals"]
        existing = json.loads((BASE/path.name).read_text())["tracks"]
        cases = list(csv.DictReader((ROOT/(key+suffix)).read_text().splitlines()))
        if len(cases) != end//5:
            raise ValueError("Missing windows")
        for i,item in enumerate(cases):
            row = {k:item[k] for k in ("case","file","start","end","label")}
            a,b = float(row["start"]),float(row["end"])
            if (a,b)!=(5*i,5*(i+1)):
                raise ValueError("Unexpected window")
            row["v16"] = sum(a<=e["pickup"]["seconds"]<b for e in existing)
            p = [e for e in proposed if a<=e["seconds"]<b]
            row["motion"] = len(p)
            for name in ("direction","uncalibrated","temporal"):
                row[name] = sum(e[name] for e in p)
            rows.append(row)
    with (out/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {}
    for source in [*CASES,"pooled"]:
        valid = [r for r in rows if r["label"] in {"yes","no"} and
                 (r["file"]==source+".mp4" or source=="pooled")]
        report[source] = {k:operating_metrics([r["label"]=="yes" for r in valid],
                                               [r[k]>0 for r in valid])
                          for k in ("v16","motion","direction","uncalibrated","temporal")}
    report.update(status="NO-GO", identity=None, placement=None, staff=None,
                  uncertain=len(rows)-len(valid), research_only=True)
    write(out/"summary.json",report)
    print(json.dumps(report))


if __name__ == "__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
