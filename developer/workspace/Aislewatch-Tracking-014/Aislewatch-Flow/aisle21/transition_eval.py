"""Apply a frozen local veto to Q19's already-assessed development paths. No fitting."""
from collections import defaultdict
from pathlib import Path
import sys,time
import numpy as np
import cv2 as cv
from aisle18.replay import CASES,ROOT,inputs,digest,write,load,memory
from aisle18 import measure as m
from aisle19 import full
from aisle20 import burst,burst_eval,texture,texture_eval
from . import transition as z


def requirement(row):
    a,b=(round(row[k]*10) for k in ("first","last"))
    if b<=a:
        return []
    return [(row["case"] if n<b else row["other"],n) for n in range(a,b+1)]


def tasks(k,assigned,rivals):
    prior,unused=burst_eval.schedule(k,assigned,rivals)
    tracks={r["item_id"]:r for r in m.verified(full.HERE/"native",k)["tracks"]}
    req=defaultdict(list)
    for row in prior:
        row.pop("reason",None)
        need=requirement(row)
        if not need:
            row["reason"]="no transition"
        for name,n in need:
            if name not in assigned:
                row["reason"]="no matched path"
                break
            points=burst_eval.arm(tracks[assigned[name]],[n])
            if not points:
                row["reason"]="missing or disputed observation"
                break
            req[n*3].append((name,n,points[0]))
    return prior,req


def stamp(fit):
    return dict(code=digest(Path(__file__)),frozen=digest(fit/"frozen.json"),
                comparator=burst_eval.stamp(burst.HERE/"fit"),jobs=digest(burst.HERE/"crops.json"),
                production=False,training=False)


def validate(rows,thresholds):
    keys=("case","other","group","first","last")
    prior=load(burst.HERE/"crops.json")["rows"]
    if [[r[k] for k in keys] for r in rows]!=[[r[k] for k in keys] for r in prior]:
        raise ValueError("Unpaired diagnostics")
    for row in rows:
        if "reason" in row:
            if "scores" in row or "transitions" in row:
                raise ValueError("Unavailable case scored")
            continue
        expected=len(requirement(row))-1
        if expected<=0 or set(row["transitions"])!=set(thresholds):
            raise ValueError("Bad method or interval")
        for k,v in row["transitions"].items():
            if len(v)!=expected or not np.isfinite(v).all() or min(v)!=row["scores"][k]:
                raise ValueError("Unverified transition")
    return burst_eval.summarize(rows,thresholds)


def run(media,fit,target):
    start=time.perf_counter()
    cv.setNumThreads(1)
    before=stamp(fit)
    trees,cut=z.restore(fit)
    if load(burst.HERE/"crops.json")["receipt"]!=before["comparator"]:
        raise ValueError("Changed comparison")
    rivals=[r for r in load(texture.HERE/"crops.json")["rows"] if r["group"]=="rival"]
    assigned={r["case"]:r["candidate"] for r in m.read(full.HERE/"scores"/"links.csv")
              if r["variant"]=="native" and r["five_point"]=="1"}
    if set(assigned)!=set(load(full.HERE/"scores"/"sensitivity.json")["cases"]["native"]["primary"]):
        raise ValueError("Unexpected link selection")
    rows=[]
    for k,(end,_) in CASES.items():
        path,_=inputs(media,k)
        jobs,requests=tasks(k,assigned,rivals)
        chips=texture_eval.extract(path,requests,end)
        for row in jobs:
            if "reason" not in row:
                sequence=[chips[point] for point in requirement(row)]
                local=np.array([z.pair(a,b) for a,b in zip(sequence,sequence[1:])])
                scores=z.paths(trees,local,np.arange(len(local)))
                row["transitions"]={name:v.tolist() for name,v in scores.items()}
                row["scores"]={name:float(v.min()) for name,v in scores.items()}
            rows.append(row)
        del chips
    totals=validate(rows,cut)
    if stamp(fit)!=before:
        raise ValueError("Inputs changed")
    write(target,dict(receipt=before,cut=cut,rows=rows,totals=totals,elapsed_s=time.perf_counter()-start,
                      peak_bytes=memory(),commercial_release=False,staff=None,placement=None))
    print(totals)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
