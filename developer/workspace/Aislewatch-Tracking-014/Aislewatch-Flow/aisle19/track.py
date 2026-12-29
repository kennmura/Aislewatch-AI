"""Locked T19 and controls on archived V18 choices. No threshold searches."""
from collections import defaultdict
from pathlib import Path
from threading import Event
import sys,time
import numpy as np
from aisle18 import measure as m
from aisle18.replay import CASES,digest,load,write,frames,inputs,memory,collisions
from . import shape,refine,boundary,motion


def stamp(motions,fit):
    files = load(motions/"manifest.json")["files"]
    if (any(digest(motions/k)!=d for k,d in files.items()) or
        load(motions/"freeze.json")!=motion.provenance(fit) or
        set(files)!={"freeze.json","calibration.json","calibration-metrics.json",
                     "validation-metrics.json","diagnostic-metrics.json"}):
        raise ValueError("Mismatched calibration")
    return dict(parent=refine.fingerprint(fit),code=digest(Path(__file__)),
                tracker=digest(motions/"manifest.json"))


def patches(path,end,tracks):
    pending = defaultdict(list)
    for tr in tracks:
        for p in tr["points"]:
            if p[1] is not None:
                n = round(p[0]*10)
                pending[n].append((tr["item_id"],p))
    images,keys = [],[]
    n=5
    for t,im,_ in frames(path,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(n/10-t)>1e-6:
            raise ValueError("Irregular stream")
        for label,p in pending.pop(n,()):
            if abs(t-p[0])>1e-6:
                raise ValueError("Misaligned observation")
            h,w = im.shape[:2]
            images.append(shape.patch(im,np.array(p[1:5])*[w,h,w,h]))
            keys.append((label,n))
        n+=1
    if n!=end*10 or pending or len(set(keys))!=len(keys):
        raise ValueError("Incomplete coverage")
    return np.array(images),keys


def run(media,fit,motions,out):
    shape.setup()
    receipt = stamp(motions,fit)
    net,_,_ = shape.restore(fit)
    weights = load(motions/"calibration.json")["weights"]
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for k,(end,_) in CASES.items():
        start = time.perf_counter()
        path,_ = inputs(media,k)
        parent = m.verified(refine.PARENT,k)
        rows,cuts = boundary.exclusive(parent["tracks"])
        images,ids = patches(path,end,rows)
        corrections = motion.offsets(net,images,ids)
        offsets = {name:values.tolist() for name,values in motion.controls(corrections,weights).items()}
        result = dict(source_sha256=digest(path),keys=ids,cuts=cuts,offsets=offsets,
                      elapsed_s=time.perf_counter()-start,peak_bytes=memory(),
                      alerts=False,staff=None,placement=None,commercial_release=False)
        write(out/(k+".json"),result)
        print(k,len(images),result["elapsed_s"],result["peak_bytes"],flush=True)
    if stamp(motions,fit)!=receipt:
        raise ValueError("Dependencies changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def inclusive(refined,prior):
    if [t["item_id"] for t in refined]!=[t["item_id"] for t in prior]:
        raise ValueError("Unexpected IDs")
    return [dict(r,disputes=sorted(set(r["disputes"]+p["disputes"])))
            for r,p in zip(collisions(refined),prior)]


def variants(folder,k,fit,motions):
    if load(folder/"freeze.json")!=stamp(motions,fit):
        raise ValueError("Wrong study")
    data = m.verified(folder,k)
    parent = m.verified(refine.PARENT,k)
    rows,cuts = boundary.exclusive(parent["tracks"])
    times = [t["proposal"] for t in rows]
    yield "B19",rows,times
    lookup = {(r["item_id"],round(p[0]*10)):(r["item_id"],p[0])
              for r in rows for p in r["points"] if p[1] is not None}
    keys = list(map(tuple,data["keys"]))
    if set(keys)!=set(lookup) or len(keys)!=len(lookup) or data["cuts"]!=cuts:
        raise ValueError("Missing boxes")
    if set(data["offsets"])!={"single","d4","temporal","half","single_cal","d4_cal","temporal_cal"}:
        raise ValueError("Missing ablation")
    for name,offsets in data["offsets"].items():
        values = {lookup[key]:np.asarray(d) for key,d in zip(keys,offsets,strict=True)}
        refined = refine.adjust(rows,values)
        yield name,inclusive(refined,rows),times


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
