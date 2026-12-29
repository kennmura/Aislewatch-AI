"""Retrospective, one-to-one fusion of frozen motion and contact events."""
import csv
import sys
import time
from pathlib import Path
import numpy as np
import scipy
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from .__main__ import STUDY,OLD,read
from aisle17.temporal_eval import digest,write,CASES,inputs
from aisle17.temporal import operating_metrics


def fuse(contacts,flow,radius):
    cost = np.zeros((len(contacts),len(flow)+len(contacts)))
    for i,c in enumerate(contacts):
        for j,f in enumerate(flow):
            dt = abs(f["seconds"]-c["end"])
            dx = abs(f["x"]-c["x"])/radius
            if dt<=1 and dx<=1:
                cost[i,j] = 2*len(contacts)+1-dt-dx
    result = []
    for i,j in zip(*linear_sum_assignment(-cost)):
        row = dict(contacts[i])
        match = bool(cost[i,j]>0)
        row.update(matched=match,previous=bool(row["temporal"]),flow_index=int(j) if match else None,
                   gated=bool(match and row["temporal"]),
                   temporal=bool(match and flow[j]["temporal"]))
        result.append(row)
    return result


def freeze():
    receipts = {}
    for key,folder in (("contact",OLD/"t3"),("flow",STUDY/"flow")):
        receipts[key] = {k:digest(folder/(k+".json")) for k in CASES}
        if receipts[key]!=read(folder/"predictions.json"):
            raise ValueError("Prediction mismatch")
    return dict(receipts=receipts,code=digest(Path(__file__)),plan=digest(STUDY/"CONSENSUS-PLAN.md"),
                scipy=scipy.__version__,np=np.__version__,research_only=True)


def run(media,out):
    out.mkdir(exist_ok=False,parents=True)
    initial = freeze()
    write(out/"freeze.json",initial)
    for name in CASES:
        start = time.perf_counter()
        raw = read(OLD/"t3"/(name+".json"))
        records = read(STUDY/"flow"/(name+".json"))
        if raw["source_sha256"]!=records["source_sha256"]:
            raise ValueError("Different media")
        path,_ = inputs(media,name)
        if digest(path)!=raw["source_sha256"]:
            raise ValueError("Geometry source mismatch")
        cap = cv.VideoCapture(str(path),cv.CAP_FFMPEG)
        try:
            width,height = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if min(width,height)<=0:
            raise ValueError("Unavailable geometry")
        proposals = fuse(raw["proposals"],records["proposals"],2*round(.062*min(width,height))/width)
        write(out/(name+".json"),dict(proposals=proposals,source_sha256=raw["source_sha256"],
              elapsed_s=time.perf_counter()-start,alerts_enabled=False,research_only=True))
    if freeze()!=initial:
        raise ValueError("Input changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def compare(out):
    if read(out/"freeze.json")!=freeze() or read(out/"predictions.json")!={k:digest(out/(k+".json")) for k in CASES}:
        raise ValueError("Prediction mismatch")
    rows = list(csv.DictReader((STUDY/"flow"/"windows.csv").read_text().splitlines()))
    predictions = {k+".mp4":read(out/(k+".json"))["proposals"] for k in CASES}
    for row in rows:
        a,b = float(row["start"]),float(row["end"])
        relevant = [p for p in predictions[row["file"]] if a<=p["seconds"]<b]
        for key in ("matched","gated","temporal"):
            row["consensus_"+key] = sum(c[key] for c in relevant)
    summary = {}
    for name in (*CASES,"pooled"):
        valid = [r for r in rows if r["label"] in ("yes","no") and
                    (name=="pooled" or r["file"]==name+".mp4")]
        summary[name] = {key:operating_metrics([r["label"]=="yes" for r in valid],
                                              [int(r[key])>0 for r in valid])
                         for key in ("v16","t1_motion","t3_temporal","flow_temporal",
                                     "consensus_matched","consensus_gated","consensus_temporal")}
    if len(rows)!=51 or len(valid)!=49:
        raise ValueError("Missing windows")
    summary.update(status="NO-GO",uncertain=2,research_only=True,
                   regressions=[r for r in rows if r["case"] in ("M1F23","M10F18")])
    return rows,summary


def score(out):
    rows,summary = compare(out)
    with (out/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out/"summary.json",summary)
    print(summary["pooled"])
    print(summary["regressions"])


def verify(out):
    rows,summary = compare(out)
    if (read(out/"summary.json")!=summary or list(csv.DictReader((out/"windows.csv").read_text().splitlines()))
            !=[{k:str(v) for k,v in r.items()} for r in rows]):
        raise ValueError("Changed scores")
    print("Verified J18 development comparison. NO-GO.")


if __name__=="__main__":
    {"run":run,"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
