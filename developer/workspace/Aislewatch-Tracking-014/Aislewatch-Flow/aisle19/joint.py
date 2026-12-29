"""Recreate joint proposals, trajectories and ownership from raw developer frames only."""
from collections import deque
from pathlib import Path
import sys,time
from threading import Event
import cv2 as cv
import numpy as np
from aisle16.follow import xyxy
from aisle18 import nano,seed,compound
from aisle18.replay import (CASES,RUNS,STUDY,digest,load,memory,write,Surface,frames,inputs,locate)
from .pairs import isolate,body
from . import boundary

STORAGE = RUNS/"joint19"
ARMS = ("isolated",*isolate.ARMS)


def stamp():
    return dict(plan=digest(STORAGE/"PLAN.md"),module=digest(Path(__file__)),
                base=compound.stamp(),pairing=digest(Path(body.__file__)),
                appearance=digest(Path(body.__file__).with_name("__init__.py")),
                isolated=digest(Path(isolate.__file__)),ownership=digest(Path(boundary.__file__)))


def alternatives(file,zones,end,params,trees,raw,marks):
    proposals = raw["proposals"]
    accepted_times = {tr["proposal"] for tr in raw["tracks"]}
    strong = [p for p in proposals if p["seconds"] in accepted_times]
    images = deque(maxlen=12)
    extra = {key:[] for key in ARMS}
    seeds = []
    n = 5
    for t,im,period in frames(file,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-n/10)>1e-6 or abs(period-1/30)>1e-6:
            raise ValueError("Video timing mismatch")
        if n==5:
            bg = im
            camera = Surface(bg,[z["box"] for z in zones])
            pairs = [p["pair"] for p in marks["confirmed"] if
                     isolate.isolated(*(proposals[i] for i in p["pair"]),strong,camera)]
            indices = sorted(i for p in pairs for i in p)
            if len(set(indices))!=len(indices):
                raise ValueError("Shared weak pickup")
            pending = deque(indices)
            extra["isolated"] = [tr for tr in marks["tracks"]["body_source"]
                                if tr["item_id"] in {f"body-{i}" for i in indices}]
        n+=1
        images.append((t,im))
        while pending and t+1e-6>=proposals[pending[0]]["end"]+.6:
            i = pending.popleft()
            e = proposals[i]
            options = (seed.choose(seed.candidates(images,e,camera,bg,trees),camera.size,False),
                       locate(images,e,camera,bg),isolate.lipseed(images,e,camera,bg))
            for name,row in zip(isolate.ARMS,options,strict=True):
                if row is None:
                    continue
                when = row[1]
                box = row[2] if name=="lip" else xyxy(row[3],row[2])
                seeds.append(dict(item_id=f"{name}-{i}",proposal=e["seconds"],variant=name,
                    begin=max(0,when-4.5),proposal_end=e["end"],seed_time=when,box=box,temporal=False))
    if n!=end*10 or pending:
        raise ValueError("Incomplete playback")
    if seeds:
        for tr in nano.replay(file,end,10,params,seeds)["tracks"]:
            extra[tr["variant"]].append(tr)
    return extra,pairs,[proposals[i]["seconds"] for i in indices]


def run(media,models,out):
    cv.setNumThreads(1)
    receipt = stamp()
    if receipt["base"]["forest"]!="cf5c0539184e575a2a66d1cf6c003db1c3ff99402f7a65a9f40bb7ddcb413a0e":
        raise ValueError("Localizer changed")
    params = nano.config(models,2)
    with np.load(STUDY/"fit"/"weights.npz",allow_pickle=False) as z:
        trees = z["patch"]
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for k,(end,_) in CASES.items():
        start = time.perf_counter()
        file,zones = inputs(media,k)
        raw = compound.analyze(file,zones,end,params,trees)
        print(k,"base",len(raw["tracks"]),raw["elapsed_s"],flush=True)
        marks = body.analyze(file,zones,raw["proposals"],end,params)
        extra,pairs,times = alternatives(file,zones,end,params,trees,raw,marks)
        cuts = {tag:boundary.exclusive(raw["tracks"]+extra[tag])[1] for tag in ARMS}
        result = dict(source_sha256=digest(file),base=raw,pairs=pairs,times=times,
                      extras=extra,cuts=cuts,elapsed_s=time.perf_counter()-start,peak_bytes=memory(),
                      research_only=True,alerts=False,placement=None,staff=None,commercial_release=False)
        write(out/(k+".json"),result)
        print(k,pairs,result["elapsed_s"],result["peak_bytes"],flush=True)
    nano.config(models,2)
    if receipt!=stamp():
        raise ValueError("Inputs changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
