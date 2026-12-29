"""S19 offline inference and original-dispute control, no access to item labels."""
from pathlib import Path
from threading import Event
from collections import defaultdict
import time,sys
import numpy as np
from aisle18.replay import CASES,STUDY,load,write,digest,memory,frames,inputs,collisions
from aisle18.measure import verified
from . import shape,boundary

PARENT = STUDY/"compound"


def fingerprint(fit):
    return dict(fit=digest(fit/"fit.json"),weights=digest(fit/"weights.npz"),
                parent=digest(PARENT/"predictions.json"),shape=shape.stamp(),
                code=digest(Path(__file__)),boundary=digest(Path(boundary.__file__)))


def corrected(box,delta):
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite correction")
    x,y,r,b = box
    half = np.array([r-x,b-y])*.5
    rect = np.array([x,y,x,y])+np.tile(half,2)*(1+2*shape.xyxy(delta))
    l,t,u,v = np.clip(rect,0,1)
    if u<=l or v<=t:
        return [None]*4
    return [float(l),float(t),float(u),float(v)]


def adjust(tracks,offsets):
    out = []
    for r in tracks:
        points = []
        for p in r["points"]:
            if p[1] is None:
                points.append(p)
                continue
            b = corrected(p[1:5],offsets[(r["item_id"],p[0])])
            points.append([p[0],*b, p[-1] if b[0] is not None else 0.])
        out.append(dict(r,points=points))
    return out


def replay(path,end,rows,fit):
    net,alpha,constant = fit
    begin = time.perf_counter()
    pending = defaultdict(list)
    for r in rows:
        for t,x,y,u,v,_ in r["points"]:
            if x is not None:
                pending[round(t*10)].append(((r["item_id"],t),np.array([x,y,u,v])))
    images,keys = [],[]
    count=0
    for t,im,_ in frames(path,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-(.5+count/10))>1e-6:
            raise ValueError("Dropped frame")
        count+=1
        for key,rect in pending.pop(round(t*10),()):
            if abs(key[1]-t)>1e-6:
                raise ValueError("Frame mismatch")
            h,w = im.shape[:2]
            images.append(shape.patch(im,rect*np.array([w,h,w,h])))
            keys.append(key)
    if pending or count!=(end-.5)*10 or len(set(keys))!=len(keys):
        raise ValueError("Incomplete image sequence")
    learned = shape.predict(net,shape.tensor(images))*alpha
    series = {"S19":adjust(rows,dict(zip(keys,learned))),
              "median":adjust(rows,{k:constant for k in keys})}
    return dict(source_sha256=digest(path),series=series,samples=count,patches=len(keys),
                elapsed_s=time.perf_counter()-begin,peak_bytes=memory(),
                alerts=False,staff=None,placement=None,commercial_release=False)


def run(media,fit,out):
    shape.setup()
    receipt = fingerprint(fit)
    params = shape.restore(fit)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        base = verified(PARENT,name)
        path,_ = inputs(media,name)
        data = replay(path,end,base["tracks"],params)
        write(out/(name+".json"),data)
        print(name,data["patches"],data["elapsed_s"],data["peak_bytes"],flush=True)
    if fingerprint(fit)!=receipt:
        raise ValueError("Changed S19 dependencies")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,k,fit):
    if load(folder/"freeze.json")!=fingerprint(fit):
        raise ValueError("Changed inputs")
    base = verified(PARENT,k)["tracks"]
    times = [tr["proposal"] for tr in base]
    data = verified(folder,k)
    keep = lambda rows:[(tr["item_id"],tr["proposal"],tr["seed_time"],[p[0] for p in tr["points"]]) for tr in rows]
    if any(keep(rows)!=keep(base) for rows in data["series"].values()):
        raise ValueError("Unmatched observations")
    raw = collisions(base)
    yield "V18",raw,times
    yield "B19",boundary.exclusive(base)[0],times
    yield "median",collisions(data["series"]["median"]),times
    refined = collisions(data["series"]["S19"])
    yield "S19",refined,times
    yield "S19_strict",[dict(a,disputes=sorted(set(a["disputes"]+b["disputes"]))) for a,b in zip(refined,raw)],times
    yield "S19_boundary",boundary.exclusive(refined)[0],times


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
