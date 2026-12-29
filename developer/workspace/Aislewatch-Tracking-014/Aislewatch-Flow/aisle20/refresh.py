"""L20. Forward-only template refresh using only observations on one Q19 trajectory."""
import sys,time
from pathlib import Path
from threading import Event
from collections import defaultdict
import numpy as np
import cv2 as cv
from aisle16.follow import pixel
from aisle18 import nano,measure as m
from aisle18.replay import RUNS,CASES,digest,inputs,frames,load,write,memory
from aisle19 import full,track,transport


HERE=RUNS/"return20"
RATES=(10,30)


def anchor(tr,zones):
    seed=round(10*tr["seed_time"])
    begin=max(tr["proposal"],tr["seed_time"])
    history=[]
    choices=[]
    for p in tr["points"]:
        t,x,y,r,b,c=p
        if t<tr["seed_time"]:
            continue
        if (t>begin+2 or round(t*10)!=seed or x is None or t in tr["disputes"]):
            break
        seed+=1
        if t<begin:
            continue
        if any(x<u and r>l and y<v and b>h for l,h,u,v in (z["box"] for z in zones)):
            history.clear()
            continue
        history.append(p)
        if len(history)<4:
            continue
        recent=history[-4:]
        # Four observations span three 100 ms intervals. Prefer a steady unoccluded view.
        widths=np.array([q[3]-q[1] for q in recent])
        heights=np.array([q[4]-q[2] for q in recent])
        if min(min(widths),min(heights))<=0 or min(q[-1] for q in recent)<.7:
            continue
        movement=np.array([((q[1]+q[3])/2,(q[2]+q[4])/2) for q in recent])
        drift=np.diff(movement,axis=0)/np.array([widths.mean(),heights.mean()])
        score=c/(1+np.linalg.norm(drift,axis=1).mean())
        choices.append((score,p))
    return max(choices,key=lambda p:p[0])[1] if choices else None


def replace(row,new,t):
    first=next(p for p in row["points"] if p[0]==t)
    if not new or new[0]!=first:
        raise ValueError("Changed anchor")
    if any(abs(p[0]-t-i/10)>1e-6 for i,p in enumerate(new)):
        raise ValueError("Discontinuous replacement")
    return dict(row,points=[p for p in row["points"] if p[0]<t]+new)


def run_video(video,zones,end,original,params):
    start=time.perf_counter()
    pending=defaultdict(list)
    for r in original:
        p=anchor(r,zones)
        if p:
            pending[round(30*p[0])].append((r,p))
    result={str(hz):{} for hz in RATES}
    elapsed={str(hz):0. for hz in RATES}
    active=[]
    count=0
    for t,im,period in frames(video,Event(),30,1800):
        if t>=end:
            break
        if abs(t-count/30)>1e-6 or abs(period-1/30)>1e-6:
            raise ValueError("Frame clock changed")
        keep=[]
        for hz,tracker,row,limit in active:
            if t>limit:
                continue
            if count%(30//hz)==0:
                tick=time.perf_counter()
                ok=nano.update(tracker,t,im,row)
                elapsed[str(hz)]+=time.perf_counter()-tick
                if not ok:
                    continue
            keep.append((hz,tracker,row,limit))
        active=keep
        for original_row,p in pending.pop(count,[]):
            for hz in RATES:
                tr=cv.TrackerNano_create(params)
                tr.init(im,pixel(p[1:5],im))
                key=original_row["item_id"]
                row=dict(points=[p])
                result[str(hz)][key]=row
                active.append((hz,tr,row,original_row["proposal_end"]+9.))
        count+=1
    if count!=end*30 or pending:
        raise ValueError("Missing frame or anchor")
    return dict(source_sha256=digest(video),rates=result,samples=count,update_s=elapsed,
          research_only=True,placement=None,staff=None,elapsed_s=time.perf_counter()-start,peak_bytes=memory())


def modify(original,rows):
    candidate=list(original)
    changed=[]
    conflicts=[]
    for i,tr in enumerate(original):
        key=tr["item_id"]
        if key not in rows:
            continue
        pts=[p for p in rows[key]["points"] if round(30*p[0])%3==0]
        trial=list(candidate)
        trial[i]=replace(tr,pts,pts[0][0])
        if transport.pairs(trial)-transport.pairs(original):
            conflicts.append(key)
            continue
        changed.append(key)
        candidate=trial
    return track.inclusive(candidate,original),changed,conflicts


def stamp():
    return dict(code=digest(Path(__file__)),source=digest(full.HERE/"native"/"predictions.json"),
                plan=digest(HERE/"PLAN.md"),weights=nano.PIN[2],cv=cv.__version__,
                modules=[digest(Path(q.__file__)) for q in (nano,track,transport)])


def run(media,models,out):
    cv.setNumThreads(1)
    before=stamp()
    params=nano.config(models,2)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",before)
    for k,(end,_) in CASES.items():
        file,zones=inputs(media,k)
        tr=m.verified(full.HERE/"native",k)["tracks"]
        print(k,len(tr),sum(anchor(r,zones) is not None for r in tr),flush=True)
        data=run_video(file,zones,end,tr,params)
        write(out/(k+".json"),data)
        print(k,data["update_s"],data["elapsed_s"],data["peak_bytes"],flush=True)
    if before!=stamp():
        raise ValueError("Model settings changed")
    nano.config(models,2)
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
