"""K19. Preserve prior disputes. Fall back on whole tracks when corrections collide."""
from pathlib import Path
from threading import Event
from collections import defaultdict,deque
import sys,time
import cv2 as cv
import numpy as np
from aisle18.replay import (frames,inputs,CASES,RUNS,write,load,digest,memory,collisions)
from aisle18 import measure as m
from . import correct,track

STUDY = RUNS/"transport19"


def pairs(rows):
    from aisle16.follow import iou
    from aisle16.history import as_size
    occupied = defaultdict(list)
    result = set()
    for r in rows:
        key = r["item_id"]
        for t,l,y,u,v,_ in r["points"]:
            if l is None:
                continue
            b = as_size((l,y,u,v))
            for prev,a in occupied[t]:
                if iou(a,b)>=.55:
                    result.add((t,prev,key))
            occupied[t].append((key,b))
    return result


def fallback(prior,adjusted):
    profile = lambda rows:[(tr["item_id"],[(p[0],p[1] is None) for p in tr["points"]]) for tr in rows]
    if profile(prior)!=profile(adjusted) or len(set(t["item_id"] for t in prior))!=len(prior):
        raise ValueError("Changed input coverage")
    raw = pairs(prior)
    revoked = set()
    while True:
        rows = [a if a["item_id"] in revoked else b for a,b in zip(prior,adjusted,strict=True)]
        fresh = pairs(rows)-raw
        if not fresh:
            return track.inclusive(rows,prior),sorted(revoked)
        denied = {k for _,k1,k2 in fresh for k in (k1,k2)}
        if not denied-revoked:
            raise ValueError("Unrecoverable conflict")
        revoked.update(denied)


def advect(old,now,box):
    h,w = old.shape
    scale = np.array([w,h,w,h])
    l,t,r,b = np.rint(box*scale).astype(int)
    if r-l<4 or b-t<4:
        return None
    q = cv.goodFeaturesToTrack(old[t:b,l:r],48,.014,3,blockSize=3)
    if q is None:
        return None
    q += np.float32([l,t])
    opts = dict(winSize=(13,13),maxLevel=2,criteria=(3,15,.015))
    f,ok,e = cv.calcOpticalFlowPyrLK(old,now,q,None,**opts)
    back,valid,_ = cv.calcOpticalFlowPyrLK(now,old,f,None,**opts)
    valid = ((ok[:,0]>0)&(valid[:,0]>0)&(e[:,0]<30)&
             (np.linalg.norm((q-back)[:,0,:],axis=1)<1.3))
    if valid.sum()<3:
        return None
    dv = np.median((f-q)[valid,0],axis=0)
    return np.clip(box+np.tile(dv,2)/scale,0,1)


def project(file,end,original,corrected,selected):
    evidence = {}
    for tr,updated in zip(original,corrected,strict=True):
        for a,b in zip(tr["points"],updated["points"],strict=True):
            k = tr["item_id"]
            if k in selected and b[1] is not None and a[0] not in tr["disputes"]:
                evidence[k,round(a[0]*10)] = (np.array(a[1:5]),np.array(b[1:5]))
    predictions = {key:{} for key in ("position","box","relative")}
    buf = deque(maxlen=3)
    count = 5
    for t,im,_ in frames(file,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-count/10)>1e-5:
            raise ValueError("Missing sample")
        buf.append(cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        n = count-1
        count+=1
        if len(buf)<3:
            continue
        for k in sorted(selected):
            seq = [(k,n+d) for d in (-1,0,1)]
            if not all(i in evidence for i in seq):
                continue
            anchor,b = evidence[k,n]
            rel = anchor+np.median([evidence[key][1]-evidence[key][0] for key in seq],axis=0)
            if np.all(rel[2:]>rel[:2]):
                predictions["relative"][k,n] = np.clip(rel,0,1)
            a = advect(buf[0],buf[1],evidence[seq[0]][1])
            c = advect(buf[2],buf[1],evidence[seq[2]][1])
            if a is None or c is None:
                continue
            estimates = np.stack([a,b,c])
            center = np.median((estimates[:,:2]+estimates[:,2:])/2,axis=0)
            pos = b+np.tile(center-(b[:2]+b[2:])/2,2)
            predictions["position"][k,n] = np.clip(pos,0,1)
            predictions["box"][k,n] = np.median(estimates,axis=0)
    if count!=end*10:
        raise ValueError("Incomplete session")
    return {name:[[k,n,*box.tolist()] for (k,n),box in data.items()]
            for name,data in predictions.items()}


def paths(k,fit,policy,raw,folder):
    groups = {name:(rows,times) for name,rows,times in correct.variants(k,fit,policy,raw,folder)}
    return groups["J19"][0],groups["whole"][0],groups["J19"][1]


def stamp(fit,policy,raw,folder):
    return dict(code=digest(Path(__file__)),prior=correct.validate(fit,policy,raw),
                labels_free=digest(folder/"predictions.json"),plan=digest(STUDY/"PLAN.md"))


def run(media,fit,policy,raw,folder,out):
    cv.setNumThreads(1)
    receipt = stamp(fit,policy,raw,folder)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for k,(end,_) in CASES.items():
        start = time.perf_counter()
        path,_ = inputs(media,k)
        a,b,_ = paths(k,fit,policy,raw,folder)
        selected = set(m.verified(folder,k)["modified"])
        data = project(path,end,a,b,selected)
        result = dict(source_sha256=digest(path),observations=data,elapsed_s=time.perf_counter()-start,
                peak_bytes=memory(),status="NO-GO",staff=None,placement=None,research_only=True)
        write(out/(k+".json"),result)
        print(k,{name:len(items) for name,items in data.items()},result["elapsed_s"],result["peak_bytes"],flush=True)
    if stamp(fit,policy,raw,folder)!=receipt:
        raise ValueError("Input changes")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def modify(rows,updates):
    available = {(k,n):b for k,n,*b in updates}
    if len(available)!=len(updates):
        raise ValueError("Duplicate correction")
    result = []
    for row in rows:
        points = []
        for p in row["points"]:
            b = available.pop((row["item_id"],round(p[0]*10)),None)
            if b is not None:
                l,t,r,v = b
                if not 0<=l<r<=1 or not 0<=t<v<=1 or p[1] is None:
                    raise ValueError("Invalid correction")
                p = [p[0],*b,p[5]]
            points.append(p)
        result.append(dict(row,points=points))
    if available:
        raise ValueError("Extra corrections")
    return result


def variants(k,fit,policy,raw,folder,predictions):
    if load(predictions/"freeze.json")!=stamp(fit,policy,raw,folder):
        raise ValueError("Stale inputs")
    data = m.verified(predictions,k)
    a,b,times = paths(k,fit,policy,raw,folder)
    yield "J19",a,times,[]
    yield "G19",b,times,[]
    for tag,obs in dict(veto=[],**data["observations"]).items():
        series,denied = fallback(a,modify(b,obs))
        yield tag,series,times,denied


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
