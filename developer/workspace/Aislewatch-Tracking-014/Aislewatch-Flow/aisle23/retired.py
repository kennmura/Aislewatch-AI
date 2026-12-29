"""R23. Prediction on the two fixed, ineligible historical sources. No labels."""
from pathlib import Path
from collections import Counter,deque,defaultdict
from threading import Event
from time import perf_counter
import sys
import cv2 as cv
from . import native
from aisle22 import exclusive as e
from aisle18.replay import load,digest,inputs,CASES,APP,RUNS,frames,memory,write
from aisle18 import measure
from aisle19 import full

HERE=RUNS/"retired23"
OLD=e.HERE/"pred"
MEDIA=APP.parents[5]/"v16"/"freshA"


def specification():
    receipt=load(OLD/"predictions.json")
    if receipt["commercial_release"] is not False or load(OLD/"contract.json")!=e.stamp():
        raise ValueError("Prior contract mismatch")
    for name in CASES:
        if digest(OLD/(name+".json"))!=receipt["files"][name]:
            raise ValueError("Prior prediction changed")
    return dict(commercial_release=False,plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),
                observer=digest(Path(native.__file__)),reference=digest(OLD/"predictions.json"),
                model=digest(e.c.FIT/"frozen.json"),cv=cv.__version__)


def box32(b,shape):
    l,t,r,d=e.rect(b,shape)
    if min(r-l,d-t)<32:
        return None
    w,h=shape
    x,y=(l+r)//2,(t+d)//2
    return [(x-16)/w,(y-16)/h,(x+16)/w,(y+16)/h]


def measure_pair(recent,selected,shape,exclusive):
    if selected is None:
        return 0,"unavailable"
    if not exclusive:
        return 0,"third_track"
    obs=[[box32(b,shape) for b in row] for row in selected[1]]
    if any(b is None for row in obs for b in row):
        return 0,"too_small"
    times,images=zip(*recent)
    val,why=native.link(images,times,obs)
    alt,other=native.link(images,times,[*obs[:2],obs[2][::-1]])
    if val!=-alt or why!=other:
        raise ValueError("Directional inconsistency")
    return val,why


def predict(k):
    source,_=inputs(MEDIA,k)
    old=load(OLD/(k+".json"))
    shape=tuple(old["shape"])
    original=measure.verified(full.HERE/"native",k)
    if old["source"]!=digest(source) or original["source_sha256"]!=old["source"]:
        raise ValueError("Unknown video")
    tracks=original["tracks"]
    tasks,_=e.schedule(tracks,shape)
    bytick=defaultdict(list)
    active=Counter(round(p[0]*10) for tr in tracks for p in tr["points"])
    for row,(tick,keys,boxes,selected) in zip(old["rows"],tasks,strict=True):
        if row["tick"]!=tick or tuple(row["products"])!=keys:
            raise ValueError("History order")
        bytick[tick*3].append((keys,selected))
    result=[]
    recent=deque(maxlen=4)
    count=0
    end=CASES[k][0]
    for timestamp,im,dt in frames(source,Event(),30,1800):
        if timestamp>=end:
            break
        if (abs(dt-1/30)>1e-6 or abs(timestamp-count/30)>1e-6 or
                im.shape[:2][::-1]!=shape):
            raise ValueError("Unobserved native clock or changed geometry")
        recent.append((timestamp,im))
        for keys,selected in bytick.get(count,()):
            tick=count//3
            vote,reason=measure_pair(recent,selected,shape,
                                  all(active[t]==2 for t in range(tick-2,tick+1)))
            result.append(dict(tick=tick,products=list(keys),vote=vote,reason=reason))
        count+=1
    if count!=end*30 or len(result)!=len(tasks):
        raise ValueError("Lost input")
    return dict(rows=result,source=old["source"],frames=count,placement=None,staff=None)


def main():
    if sys.argv[1:]:
        raise ValueError("No input accepted")
    cv.setNumThreads(1)
    start=perf_counter()
    out=HERE/"pred"
    out.mkdir(exist_ok=False)
    spec=specification()
    write(out/"freeze.json",spec)
    for k in CASES:
        report=predict(k)
        print(k,len(report["rows"]),Counter(r["reason"] for r in report["rows"]),flush=True)
        write(out/(k+".json"),report)
    if specification()!=spec:
        raise ValueError("Changed source")
    write(out/"predictions.json",dict(files={k:digest(out/(k+".json")) for k in CASES},
              elapsed_s=perf_counter()-start,peak_bytes=memory(),commercial_release=False))


if __name__=="__main__":
    main()
