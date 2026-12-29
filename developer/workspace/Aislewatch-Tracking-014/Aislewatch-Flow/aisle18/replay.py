"""I18. Compare sampling and proposal gating offline. No label or camera input."""
from collections import deque
import json
from pathlib import Path
import platform
import sys
import time
from threading import Event
import cv2 as cv
import numpy as np
from aisle16.follow import iou
from aisle16.history import as_size
from aisle17.temporal import Surface
from aisle17.temporal_eval import CASES, ROOT, digest, inputs, write
from aisle17.link_eval import Route, locate, snapshot
from edge.pilot import frames

APP = Path(__file__).resolve().parent.parent
RUNS = APP.parents[3]/"release"/"runs"
SOURCE = RUNS/"temporal"/"t3"
PREV = RUNS/"links"/"replay"
STUDY = RUNS/"continuity"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def memory():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    except ImportError:
        return None


def freeze():
    paths = [APP/"aisle18"/"replay.py", APP/"aisle17"/"link_eval.py",
             APP/"edge"/"pilot.py", APP/"aisle16"/"baseline.py"]
    return dict(source=snapshot(SOURCE), files={p.name:digest(p) for p in paths},
                plan=digest(STUDY/"PROTOCOL.md"), proposals=load(SOURCE/"predictions.json"),
                python=platform.python_version(), cv=cv.__version__, numpy=np.__version__)


def collisions(rows):
    seen = {}
    result = []
    for r in rows:
        out = dict(r, disputes=[])
        for t,l,y,right,b,_ in r["points"]:
            if l is None:
                continue
            box = as_size((l,y,right,b))
            at = seen.setdefault(t,[])
            for other,rect in at:
                if iou(box,rect) >= .55:
                    out["disputes"].append(t)
                    other["disputes"].append(t)
            at.append((out,box))
        result.append(out)
    return result


def replay(path,zones,end,proposals,rate):
    start = time.perf_counter()
    pending = deque(sorted(proposals,key=lambda e:e["end"]))
    active, tracks, missing = [], [], []
    buf = deque(maxlen=74*(rate//10))
    count = 0
    peak = 0
    for t,im,period in frames(path,Event(),rate,1800):
        if t < .5:
            continue
        if t >= end:
            break
        if abs(period-1/30)>1e-6 or abs(t-(.5+count/rate))>1e-5:
            raise ValueError("Incomplete time series")
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
        count += 1
        buf.append((t,im))
        if count%rate == 0:
            peak = max(peak, memory() or 0)
        active = [a for a in active if t<=a.end and a.track.missed<3]
        for a in active:
            a.step(t,im)
        while pending and t+1e-6>=pending[0]["end"]+.6:
            e = pending.popleft()
            # Both variants must see exactly the original 10 Hz seeding grid.
            seed = locate([(s,m) for s,m in buf if abs(s*10-round(s*10))<1e-5], e,front,base)
            if seed is None:
                missing.append(e["seconds"])
                continue
            route = Route(f"route-{len(tracks)+1}",e,seed,buf,base)
            route.row["temporal"] = e["temporal"]
            route.row["proposal_end"] = e["end"]
            tracks.append(route.row)
            active.append(route)
    if count != (end-.5)*rate:
        raise ValueError("Missing samples")
    missing.extend(e["seconds"] for e in pending)
    for tr in tracks:
        tr["points"].sort(key=lambda p:p[0])
    if len(tracks)+len(missing)!=len(proposals):
        raise ValueError("Incomplete proposals")
    return dict(samples=count, rate=rate, tracks=tracks, no_seed=missing,
                elapsed_s=time.perf_counter()-start, process_peak_bytes=peak or None,
                source_sha256=digest(path), assisted=False, research_only=True, alerts=False)


def run(media,out,rate):
    if rate not in (10,30):
        raise ValueError("Expected either 10 or 30 Hz")
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    receipt = freeze()
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        path,zones = inputs(media,name)
        proposal = SOURCE/(name+".json")
        if receipt["proposals"][name] != digest(proposal):
            raise ValueError("Proposal mismatch")
        data = load(proposal)
        if data["source_sha256"]!=digest(path):
            raise ValueError("Source mismatch")
        result = replay(path,zones,end,data["proposals"],rate)
        write(out/proposal.name,result)
        print(name,rate,len(result["tracks"]),len(result["no_seed"]),
              result["elapsed_s"],result["process_peak_bytes"],flush=True)
    if receipt != freeze():
        raise ValueError("Changed inputs")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
