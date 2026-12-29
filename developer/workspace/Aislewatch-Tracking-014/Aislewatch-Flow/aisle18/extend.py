"""Late proposals. An experimental alternative to changing the pickup trigger."""
from collections import defaultdict
from pathlib import Path
from threading import Event
import time,sys
import cv2 as cv
import numpy as np
from aisle16.follow import xyxy
from . import nano
from .flowlink import PROPOSALS
from .replay import STUDY,CASES,digest,write,load,frames,inputs,Surface,collisions
from .measure import verified,compute,output

BASE = STUDY/"flowlink"
FILTER = STUDY/"repeats"


def moving(front,e,old,im,base):
    s = front.size
    x = int(round(e["x"]*(front.w-1)))
    y = int(front.lip[x])
    left,top = max(0,x-3*s),max(0,y-2*s)
    r = np.s_[top:y+4*s,left:x+3*s]
    prev = cv.cvtColor(old[r],cv.COLOR_BGR2GRAY)
    cur = cv.cvtColor(im[r],cv.COLOR_BGR2GRAY)
    mask = cv.absdiff(im[r],base[r]).max(2)
    mask = cv.dilate(np.uint8(mask>28),np.ones((7,7),np.uint8))
    pts = cv.goodFeaturesToTrack(cur,180,.014,max(2,s*.09),mask=mask,blockSize=3)
    if pts is None:
        return None
    opts = dict(winSize=(21,21),maxLevel=2,criteria=(3,15,.015))
    back,ok,err = cv.calcOpticalFlowPyrLK(cur,prev,pts,None,**opts)
    again,valid,_ = cv.calcOpticalFlowPyrLK(prev,cur,back,None,**opts)
    u,v = pts[:,0,:].T
    du,dv = (pts-back)[:,0,:].T
    use = ((ok[:,0]>0)&(valid[:,0]>0)&(err[:,0]<30)&
           (np.linalg.norm((pts-again)[:,0,:],axis=1)<2.5)&
           (np.abs(u+left-x)<=s)&(v+top-y>=-.2*s)&(v+top-y<1.8*s)&
           (dv>=s*.07)&(dv>=np.abs(du)*.45)&(np.hypot(du,dv)<2*s))
    if use.sum()<3:
        return None
    a,b = np.median(u[use])+left,np.median(v[use])+top
    extent = np.percentile(pts[use,0,:],[10,90],axis=0)
    w,h = np.rint(np.clip((extent[1]-extent[0])+.45*s,.8*s,1.6*s)).astype(int)
    l,t = int(np.clip(round(a-w/2),0,front.w-w)),int(np.clip(round(b-h/2),0,front.h-h))
    return xyxy((l,t,int(w),int(h)),im)


def seeds(video,zones,end,key,alternate):
    tracks = verified(BASE,key)
    rows = []
    if tracks["no_seed"]:
        raise ValueError("Observed proposal missing")
    events = [e for e in verified(PROPOSALS,key)["proposals"] if e["temporal"]]
    requests = defaultdict(list)
    for tr in tracks["tracks"]:
        time = tr["seed_time"]
        box, = [p[1:5] for p in tr["points"] if time==p[0]]
        row = dict(item_id=tr["item_id"],proposal=tr["proposal"],begin=max(0.,time-4.5),
                   proposal_end=tr["proposal_end"],seed_time=time,box=box,temporal=True,
                   feature_seed=False)
        rows.append(row)
        # Multiple withdrawals may fall in the same sample.
        event, = [e for e in events if e["seconds"]==tr["proposal"]
                  and e["begin"]==tr["begin"] and e["end"]==tr["proposal_end"]]
        requests[round(event["seconds"]*10)].append((row,event))
    if not alternate:
        return rows
    count = 0
    for t,im,_ in frames(video,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if not count:
            base = old = im
            front = Surface(im,[z["box"] for z in zones])
        if abs(t-.5-count/10)>1e-5:
            raise ValueError("Missing frame")
        count+=1
        for row,e in requests.pop(round(t*10),[]):
            box = moving(front,e,old,im,base)
            if box:
                row.update(box=box,seed_time=t,begin=max(0.,t-4.5),feature_seed=True)
        old = im
    if requests or count!=(end-.5)*10:
        raise ValueError("Missing localization interval")
    return rows


def stamp(kind):
    return dict(tracks=digest(BASE/"predictions.json"),events=digest(PROPOSALS/"predictions.json"),
        original=digest(FILTER/"predictions.json"),model=nano.PIN[2],cv=cv.__version__,
        code=digest(Path(__file__)),tracker=digest(Path(nano.__file__)),
        plan=digest(STUDY/"EXTEND-PLAN.md"),method=kind)


def run(media,models,out):
    cv.setNumThreads(1)
    params = nano.config(models,2)
    if out.name not in {"history","moving"}:
        raise ValueError("Specify history or moving")
    receipt = stamp(out.name)
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        start = time.perf_counter()
        video,zones = inputs(media,name)
        rows = seeds(video,zones,end,name,out.name=="moving")
        data = nano.replay(video,end,10,params,rows)
        data.update(total_s=time.perf_counter()-start)
        write(out/(name+".json"),data)
        print(name,len(rows),sum(r["feature_seed"] for r in rows),data["total_s"],flush=True)
    nano.config(models,2)
    if stamp(out.name)!=receipt:
        raise ValueError("Source changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,name):
    if stamp(folder.name)!=load(folder/"freeze.json"):
        raise ValueError("Fingerprint mismatch")
    rows = verified(folder,name)["tracks"]
    keep = verified(FILTER,name)["marks"]
    if {r["item_id"] for r in rows} != set(keep):
        raise ValueError("Changed detector")
    for tag in ("all","overlap","both"):
        chosen = []
        for tr in rows:
            d = keep[tr["item_id"]]
            if tag=="all" or (not d["earlier"] and (tag=="overlap" or not d["carried_in"])):
                chosen.append(tr)
        yield folder.name+"_"+tag,collisions(chosen),[r["proposal"] for r in chosen]


def score(folder,out):
    output(out,compute(lambda name:variants(folder,name)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
