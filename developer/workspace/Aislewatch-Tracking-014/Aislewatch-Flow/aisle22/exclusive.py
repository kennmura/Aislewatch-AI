"""E22 disjoint native center evidence. Motion still uses unmodified outer boxes."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2 as cv
import time,sys
from . import contest as c
from aisle18.replay import RUNS,CASES,load,digest,write,inputs,memory
from aisle18 import measure
from aisle19 import full

HERE=RUNS/"exclusive22"
BASE=c.HERE/"pred2"
SCALES=(1.,.9,.8,.75)
MODES=("edge","deep","copy","absent")
SEEDS=range(72200,72300)


def rect(b,shape):
    if len(b)!=4 or not (0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1):
        raise ValueError("Invalid box")
    return tuple(round(v*d) for v,d in zip(b,shape*2,strict=True))


def disjoint(u,v):
    return u[2]<=v[0] or v[2]<=u[0] or u[3]<=v[1] or v[3]<=u[1]


def inset(b,s):
    if s==1.:
        return b
    l,t,r,d=b
    dx,dy=(r-l)*(1-s)/2,(d-t)*(1-s)/2
    return [l+dx,t+dy,r-dx,d-dy]


def select(boxes,shape,extra=None):
    if len(boxes)!=3 or any(len(row)!=2 for row in boxes):
        raise ValueError("Unexpected history")
    if any(b is None for pair in boxes for b in pair):
        return None
    extra=extra if extra is not None else [[],[],[]]
    full=[[rect(b,shape) for b in pair] for pair in boxes]
    if any(v is None for hist in extra for v in hist):
        return None
    for scale in SCALES:
        inner=[[inset(b,scale) for b in pair] for pair in boxes]
        if not c.allowed(inner):
            continue
        ok=True
        for row,ref,others in zip(inner,full,extra,strict=True):
            for i,region in enumerate(row):
                a=rect(region,shape)
                if (min(a[2]-a[0],a[3]-a[1])<4 or not disjoint(a,ref[1-i]) or
                      any(not disjoint(a,rect(b,shape)) for b in others)):
                    ok=False
        if ok:
            return scale,inner
    return None


def schedule(tracks,shape):
    jobs,unused=c.competition(tracks)
    others=defaultdict(dict)
    for tr in tracks:
        for p in tr["points"]:
            others[round(p[0]*10)][tr["item_id"]]=p[1:5] if p[1] is not None and p[0] not in tr["disputes"] else None
    requests=defaultdict(list)
    entries=[]
    for n,keys,boxes in jobs:
        extras=[[b for key,b in others[t].items() if key not in keys] for t in range(n-2,n+1)]
        picked=select(boxes,shape,extras)
        if picked:
            scale,inner=picked
            for t,row in zip((n-1,n),inner[1:],strict=True):
                for key,box in zip(keys,row,strict=True):
                    requests[t*3].append((key,(n,keys,t),box))
        entries.append((n,keys,boxes,picked))
    return entries,requests


def score(rows,model,cut):
    scored=c.compare([(v[1][1] if v[1] else None,v[2],v[3]) for v in rows],model,cut)
    for (outer,picked,images,shape),s in zip(rows,scored,strict=True):
        if picked:
            scale,inner=picked
            m=c.motion(outer,shape)
            q=np.array(s["visual"])
            s.update(scale=scale,motion=m.tolist(),votes=c.combine(c.vote(m),c.vote(q,cut)),
                     reversed=c.combine(c.vote(m[:,::-1]),c.vote(q[:,::-1],cut)))
        else:
            s.update(scale=None)
    return scored


def render(seed):
    rng=np.random.default_rng(seed)
    w,h=480,320
    base=rng.integers(20,235,(5,3))
    first=c.z.texture.surface(rng,base)
    other=c.z.texture.surface(rng,base if seed%2 else rng.integers(20,235,(5,3)))
    direction=int(rng.choice([-1,1]))
    for mode in MODES:
        outer=[]
        images=[]
        for t in range(3):
            x=220+direction*t*8
            y=135+2*t
            delta=56 if mode=="deep" else 92
            frame=np.full((h,w,3),32,np.uint8)
            boxes=[]
            for i,patch in enumerate((first,first if mode=="copy" else other)):
                l=x-50+delta*i
                frame[y-60:y+60,l:l+100]=cv.resize(patch,(100,120))
                boxes.append([l/w,(y-60)/h,(l+100)/w,(y+60)/h])
            if mode=="absent" and t==1:
                boxes[0]=None
            images.append(frame)
            outer.append(boxes)
        picked=select(outer,(w,h))
        chips=None
        if picked:
            chips=[]
            for frame,row in zip(images[1:],picked[1][1:],strict=True):
                crops=[]
                for box in row:
                    l,t,r,d=rect(box,(w,h))
                    crops.append(cv.resize(frame[t:d,l:r],(32,32),interpolation=cv.INTER_AREA))
                chips.append(crops)
        yield outer,picked,chips,(w,h)


def stamp():
    return dict(code=digest(Path(__file__)),engine=c.stamp(),reference=digest(BASE/"predictions.json"),
                plan=digest(HERE/"PLAN.md"),scales=list(SCALES),controls=list(MODES),generated=[SEEDS.start,SEEDS.stop])


def run(media,out):
    cv.setNumThreads(1)
    start=time.perf_counter()
    out.mkdir(exist_ok=False)
    before=stamp()
    write(out/"contract.json",before)
    model,cut=c.z.restore(c.FIT)
    old=[]
    for seed in c.SEEDS:
        for boxes,imgs,shape in c.controls(seed):
            picked=select(boxes,shape)
            if picked and picked[0]!=1.:
                raise ValueError("Old controls no longer comparable")
            old.append((boxes,picked,imgs if picked else None,shape))
    legacy=score(old,model,cut["learned"])
    if [{k:v for k,v in r.items() if k!="scale"} for r in legacy]!=load(BASE/"generated.json"):
        raise ValueError("Original controls changed")
    new=score([r for s in SEEDS for r in render(s)],model,cut["learned"])
    write(out/"additional.json",new)
    print("Verified",len(legacy),"additional",len(new),flush=True)
    del old,legacy,new
    for k,(end,_) in CASES.items():
        p,_=inputs(media,k)
        raw=measure.verified(full.HERE/"native",k)
        base=load(BASE/(k+".json"))
        if raw["source_sha256"]!=digest(p) or base["source"]!=digest(p):
            raise ValueError("Changed media")
        shape=tuple(base["shape"])
        jobs,req=schedule(raw["tracks"],shape)
        chips=c.texture_eval.extract(p,req,end)
        entries=[]
        for n,keys,boxes,picked in jobs:
            imgs=[[chips[key,(n,keys,t)] for key in keys] for t in (n-1,n)] if picked else None
            entries.append((boxes,picked,imgs,shape))
        result=score(entries,model,cut["learned"])
        records=[dict(r,tick=t,products=list(keys)) for r,(t,keys,_,_) in zip(result,jobs,strict=True)]
        write(out/(k+".json"),dict(rows=records,source=digest(p),shape=shape,staff=None,placement=None))
        print(k,len(records),len(chips),flush=True)
        del entries,chips
    if stamp()!=before:
        raise ValueError("Updated inputs")
    write(out/"predictions.json",dict(files={k:digest(out/(k+".json")) for k in ["additional",*CASES]},
           elapsed_s=time.perf_counter()-start,peak_bytes=memory(),commercial_release=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
