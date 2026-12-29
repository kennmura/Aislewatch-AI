"""Offline C18 runner. Predictions sealed locally before reading labels."""
import csv
import io
import json
import math
import sys
import time
from pathlib import Path
from threading import Event
import cv2 as cv
import numpy as np
from edge.pilot import frames
from aisle17.temporal_eval import digest,write,inputs,CASES,ROOT,BASE
from aisle17.temporal import operating_metrics
from . import Crossings,RATE

HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent
STUDY = APP.parents[3]/"release"/"runs"/"crossing"
OLD = STUDY.parent/"temporal"
VARIANTS = ("v16","t1_motion","t3_temporal","motion","reversal","outgoing","gain","temporal","joint")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def freeze(fit):
    sources = [HERE/file for file in ("__init__.py","__main__.py","train.py")]
    sources.extend((APP/"aisle17"/"temporal.py",APP/"aisle17"/"temporal_eval.py",APP/"edge"/"pilot.py",
                    APP/"aisle16"/"baseline.py",fit/"weights.npz",fit/"fit.json",STUDY/"PROTOCOL.md"))
    sources += [ROOT/(key+"-zones.json") for key in CASES]
    fitted = read(fit/"fit.json")
    if digest(fit/"weights.npz")!=fitted["model_sha256"] or digest(HERE/"train.py")!=fitted["trainer_sha256"]:
        raise ValueError("Fit changed")
    return dict(files={p.name:digest(p) for p in sources},python=sys.version,cv=cv.__version__,
                np=np.__version__,rate=RATE,mode="offline research",alerts=False)


def replay(video,zones,bank,end,stop):
    start = time.perf_counter()
    count = 0
    search = None
    peak = None
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    for t,im,period in frames(video,stop,30,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if round((t-.5)*30)%2:
            continue
        if abs(t-(.5+count/RATE))>1e-5 or abs(period-1/30)>1e-5:
            raise ValueError("Unexpected sample")
        if search is None:
            search = Crossings(im,[z["box"] for z in zones])
        search.step(t,im)
        count+=1
        if process and count%RATE==0:
            mem = process.memory_info()
            peak = max(peak or 0,getattr(mem,"peak_wset",mem.rss))
    if stop.is_set():
        raise InterruptedError("Replay interrupted")
    if count!=math.ceil((end-.5)*RATE):
        raise ValueError("Incomplete session")
    events = search.events(bank,stop)
    if stop.is_set():
        raise InterruptedError("Replay interrupted")
    return dict(proposals=events,elapsed_s=time.perf_counter()-start,samples=count,
                process_peak_bytes=peak,source_sha256=digest(video),alerts_enabled=False,research_only=True)


def run(media,fit,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    initial = freeze(fit)
    write(out/"freeze.json",initial)
    with np.load(fit/"weights.npz",allow_pickle=False) as archive:
        bank = dict(archive)
    for name,(end,_) in CASES.items():
        result = replay(*inputs(media,name),bank,end,Event())
        write(out/(name+".json"),result)
        print(name,len(result["proposals"]),result["elapsed_s"],result["process_peak_bytes"],flush=True)
    if freeze(fit)!=initial:
        raise ValueError("Frozen input changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def comparison(fit,out):
    if freeze(fit)!=read(out/"freeze.json"):
        raise ValueError("Unexpected scorer or fit")
    checksums = read(out/"predictions.json")
    if checksums!={n:digest(out/(n+".json")) for n in CASES}:
        raise ValueError("Modified predictions")
    rows = []
    for key,(end,suffix) in CASES.items():
        path = out/(key+".json")
        events = read(path)["proposals"]
        v16 = read(BASE/path.name)["tracks"]
        old = {}
        for model in ("t1","t3"):
            folder = OLD/model
            if digest(folder/path.name)!=read(folder/"predictions.json")[key]:
                raise ValueError("Comparison changed")
            old[model] = read(folder/path.name)["proposals"]
        labels = list(csv.DictReader((ROOT/(key+suffix)).read_text().splitlines()))
        if len(labels)!=end//5:
            raise ValueError("Missing windows")
        for i,label in enumerate(labels):
            row = {k:label[k] for k in ("case","file","label","start","end")}
            a,b = float(row["start"]),float(row["end"])
            if (a,b)!=(5*i,5*(i+1)):
                raise ValueError("Incorrect boundaries")
            row["v16"] = sum(a<=r["pickup"]["seconds"]<b for r in v16)
            row["t1_motion"] = sum(a<=r["seconds"]<b for r in old["t1"])
            row["t3_temporal"] = sum(a<=r["seconds"]<b and r["temporal"] for r in old["t3"])
            p = [r for r in events if a<=r["seconds"]<b]
            row["motion"] = len(p)
            for field in VARIANTS[4:]:
                row[field] = sum(r[field] for r in p)
            rows.append(row)
    report = {}
    for key in (*CASES,"pooled"):
        valid = [r for r in rows if r["label"] in {"yes","no"}
                 and (key=="pooled" or r["file"]==key+".mp4")]
        report[key] = {k:operating_metrics([r["label"]=="yes" for r in valid],[r[k]>0 for r in valid])
                       for k in VARIANTS}
    if len(rows)!=51 or len(valid)!=49 or len({r["case"] for r in rows})!=51:
        raise ValueError("Incomplete evaluation")
    for model,expected in zip(VARIANTS,((6,16,2,25),(13,9,5,22),(10,12,6,21))):
        if tuple(report["pooled"][model][m] for m in ("tp","fn","fp","tn"))!=expected:
            raise ValueError("Baseline changed")
    report.update(status="NO-GO",identity=None,placement=None,staff=None,uncertain=2,research_only=True,
                  regressions=[r for r in rows if r["case"] in ("M1F23","M10F18")])
    return rows,report


def score(fit,out):
    rows,report = comparison(fit,out)
    with (out/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out/"summary.json",report)
    print(json.dumps(report["pooled"]))
    print(report["regressions"])


def verify(fit,out):
    rows,report = comparison(fit,out)
    expected = [{k:str(v) for k,v in row.items()} for row in rows]
    if report!=read(out/"summary.json") or list(csv.DictReader((out/"windows.csv").read_text().splitlines()))!=expected:
        raise ValueError("Saved comparison changed")
    print("Verified all C18 development windows. NO-GO.")


if __name__ == "__main__":
    {"run":run,"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
