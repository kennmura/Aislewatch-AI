"""Follow F18's automatically selected packages in an offline research replay."""
from pathlib import Path
from collections import deque
from threading import Event
import sys
import time
import cv2 as cv
from aisle16.follow import xyxy
from .replay import (STUDY,RUNS,CASES,load,digest,write,inputs,frames,locate,Surface,
                     collisions,freeze)
from . import path,nano
from .measure import verified,output,compute

PROPOSALS = RUNS/"crossing"/"flow"


def stamp():
    return dict(plan=digest(STUDY/"FLOW-LINK-PLAN.md"),code=digest(Path(__file__)),
                path=digest(Path(path.__file__)),nano=digest(Path(nano.__file__)),
                prior=freeze(),weights=nano.PIN[2],events=digest(PROPOSALS/"predictions.json"))


def localize(video,zones,events,end):
    q = deque(events)
    buf = deque(maxlen=74)
    selected,missed = [],[]
    count = 0
    for t,im,_ in frames(video,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
        count += 1
        buf.append((t,im))
        while q and t+1e-6>=q[0]["end"]+.6:
            e = q.popleft()
            seed = locate(buf,e,front,base)
            if seed is None:
                missed.append(e["seconds"])
                continue
            score,when,image,b = seed
            selected.append(dict(item_id=f"flow-{len(selected)+1}",proposal=e["seconds"],
                begin=e["begin"],proposal_end=e["end"],seed_time=when,box=xyxy(b,image),
                image_score=score,temporal=e["temporal"]))
    missed.extend(e["seconds"] for e in q)
    if len(selected)+len(missed)!=len(events) or count!=(end-.5)*10:
        raise ValueError("Incomplete localization")
    return selected,missed


def run(media,models,out):
    cv.setNumThreads(1)
    params = nano.config(models,2)
    out.mkdir(parents=True,exist_ok=False)
    receipt = stamp()
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        start = time.perf_counter()
        video,zones = inputs(media,name)
        events = [e for e in verified(PROPOSALS,name)["proposals"] if e["temporal"]]
        seeds,missing = localize(video,zones,events,end)
        r = nano.replay(video,end,10,params,seeds)
        p = path.analyze(video,zones,r["tracks"],end)
        r.update(paths=p["decisions"],no_seed=missing,total_s=time.perf_counter()-start)
        write(out/(name+".json"),r)
        print(name,len(events),len(missing),r["total_s"],flush=True)
    nano.config(models,2)
    if stamp()!=receipt:
        raise ValueError("Unexpected change")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,name):
    if load(folder/"freeze.json")!=stamp():
        raise ValueError("Changed inputs")
    r = verified(folder,name)
    events = [e for e in verified(PROPOSALS,name)["proposals"] if e["temporal"]]
    if len(events)!=len(r["tracks"])+len(r["no_seed"]):
        raise ValueError("Dropped proposals")
    yield "flow",collisions(r["tracks"]),[e["seconds"] for e in events]
    for mode in ("incoming","direction","both"):
        tracks = []
        for tr in r["tracks"]:
            d = r["paths"][tr["item_id"]]
            if mode in {"incoming","both"} and d["carried_in"]:
                continue
            if mode in {"direction","both"} and not d["direction"]:
                continue
            tracks.append(tr)
        times = [t["proposal"] for t in tracks]
        if mode=="incoming":
            times.extend(r["no_seed"])
        yield "flow_"+mode,collisions(tracks),times


def score(folder,out):
    output(out,compute(lambda key:variants(folder,key)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
