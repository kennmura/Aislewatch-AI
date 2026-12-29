"""Run pinned NanoTrack research weights on fixed local retrospective seeds."""
from collections import deque
from pathlib import Path
import sys
import time
from threading import Event
import cv2 as cv
from aisle16.follow import pixel, xyxy
from .replay import CASES, ROOT, SOURCE, STUDY, digest, inputs, frames, load, memory, write

PIN = {
    1:["f6fdf311bdc846510c2f9f0b2b8159c7e0cf5d80ed18c9079faeb32db460cba9",
       "4c987e5121cc400b6175f2168c30c84857864fe36d5e7a14df0c27e8e5b9540d"],
    2:["530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4",
       "0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9"]}


def config(folder,version):
    files = [folder/"backbone.onnx",folder/"head.onnx"]
    if [digest(p) for p in files] != PIN[version]:
        raise ValueError("Unexpected NanoTrack pair")
    p = cv.TrackerNano_Params()
    p.backbone,p.neckhead = map(str,files)
    return p


def stamp(version,rate,source):
    return dict(pins=PIN[version], version=version,rate=rate, cv=cv.__version__,
                code=digest(Path(__file__)),seed=digest(source/"predictions.json"),
                plan=digest(STUDY/"NANO-PLAN.md"),research_only=True)


def update(tr,t,im,row):
    ok,(x,y,w,h) = tr.update(im)
    c = float(tr.getTrackingScore())
    height,width = im.shape[:2]
    if (not ok or not .50<=c<=1 or not 0<=x+w*.5<width or not 0<=y+h*.5<height
            or not 4<=w<=width or not 4<=h<=height):
        row["points"].append([t,None,None,None,None,0.])
        return False
    box = max(0,x),max(0,y),min(width,x+w)-max(0,x),min(height,y+h)-max(0,y)
    row["points"].append([t,*xyxy(box,im),c])
    return True


def replay(path,end,rate,params,seeds):
    start = time.perf_counter()
    pending = deque(sorted(seeds,key=lambda r:r["seed_time"]))
    active, tracks = [],[]
    buf = deque(maxlen=74*(rate//10))
    count = peak = 0
    for t,im,period in frames(path,Event(),rate,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(period-1/30)>1e-6 or abs(t-(.5+count/rate))>1e-5:
            raise ValueError("Frame discontinuity")
        count += 1
        if count%rate==0:
            peak = max(peak,memory() or 0)
        active = [(net,r,limit) for net,r,limit in active
                  if t<=limit and update(net,t,im,r)]
        if pending and t>pending[0]["seed_time"]+1e-5:
            raise ValueError("Missing seed image")
        while pending and abs(t-pending[0]["seed_time"])<1e-5:
            p = pending.popleft()
            box = pixel(p["box"],im)
            row = {k:v for k,v in p.items() if k!="box"}
            row.update(points=[[t,*xyxy(box,im),1.]],disputes=[])
            for backwards in (True, False):
                tr = cv.TrackerNano_create(params)
                tr.init(im,box)
                if backwards:
                    for stamp,old in reversed(buf):
                        if stamp<p["begin"]-.50 or not update(tr,stamp,old,row):
                            break
                else:
                    active.append((tr,row,p["proposal_end"]+9.))
            tracks.append(row)
        buf.append((t,im))
    if pending or count != (end-.5)*rate or len(tracks)!=len(seeds):
        raise ValueError("Incomplete replay")
    for tr in tracks:
        tr["points"].sort(key=lambda p:p[0])
    return dict(samples=count,rate=rate,tracks=tracks,elapsed_s=time.perf_counter()-start,
                process_peak_bytes=peak or None,source_sha256=digest(path),assisted=False,
                research_only=True,alerts=False)


def original_seeds(source,name):
    file = source/(name+".json")
    if digest(file) != load(source/"predictions.json")[name]:
        raise ValueError("Seed receipt mismatch")
    data = load(file)
    prop = SOURCE/file.name
    if digest(prop)!=load(SOURCE/"predictions.json")[name] or data["no_seed"]:
        raise ValueError("Proposals incomplete")
    seeds = []
    for r in data["tracks"]:
        e, = [o for o in load(prop)["proposals"]
              if o["seconds"]==r["proposal"] and o["end"]==r["proposal_end"]]
        box, = [p[1:5] for p in r["points"] if p[0]==r["seed_time"]]
        seeds.append(dict(item_id=r["item_id"],proposal=r["proposal"],begin=e["begin"],
                          proposal_end=e["end"],seed_time=r["seed_time"],box=box,
                          temporal=e["temporal"]))
    return seeds


def run(media,models,out,version,rate):
    cv.setNumThreads(1)
    if rate not in (10,30):
        raise ValueError("Unsupported rate")
    source = STUDY/"hz10"
    conf = config(models,version)
    out.mkdir(parents=True,exist_ok=False)
    receipt = stamp(version,rate,source)
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        path,_ = inputs(media,name)
        result = replay(path,end,rate,conf,original_seeds(source,name))
        write(out/(name+".json"),result)
        print(name,version,rate,len(result["tracks"]),result["elapsed_s"],
              result["process_peak_bytes"],flush=True)
    if receipt!=stamp(version,rate,source):
        raise ValueError("Modified inputs")
    config(models,version)
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),*map(int,sys.argv[4:]))
