"""A20. No object can be reassigned to another trajectory."""
from pathlib import Path
import sys
from aisle16.follow import iou
from aisle16.history import as_size
from aisle18.replay import RUNS,CASES,load,write,digest,memory
from aisle18 import measure as m
from aisle19 import support,transport,full
from . import refresh
import time


HERE=RUNS/"agreement20"
METHODS=("medoid","supported","fused","historical")


def box(p):
    return as_size(p[1:5])


def point(p,a,b,arm):
    if arm not in METHODS:
        raise ValueError("Unknown comparison")
    if any(q is None or q[1] is None for q in (p,a,b)):
        return p
    if not p[0]==a[0]==b[0]:
        raise ValueError("Changed timestamp")
    x,y,z=iou(box(p),box(a)),iou(box(p),box(b)),iou(box(a),box(b))
    if arm=="medoid":
        return (p,a,b)[max(range(3),key=lambda i:(x+y,x+z,y+z)[i])]
    if z<.30 or max(x,y)>=.30:
        return p
    if arm=="historical":
        return a if x>=y else b
    if arm=="supported":
        return a if a[5]>=b[5] else b
    if a==b:
        return a
    values=[(l*a[5]+r*b[5])/(a[5]+b[5]) for l,r in zip(a[1:5],b[1:5])]
    return [p[0],*values,min(a[5],b[5])]


def jumps(rows):
    return {(tr["item_id"],p[0]) for tr in rows for prev,p in zip(tr["points"],tr["points"][1:])
            if prev[1] is not None and p[1] is not None and iou(box(prev),box(p))==0}


def modify(original,rates,method):
    if set(rates["10"])!=set(rates["30"]):
        raise ValueError("Unpaired tracks")
    adjusted=[]
    for tr in original:
        key=tr["item_id"]
        if key not in rates["10"]:
            adjusted.append(tr)
            continue
        candidates=[rates[k][key]["points"] for k in ("10","30")]
        if candidates[0][0]!=candidates[1][0] or candidates[0][0] not in tr["points"]:
            raise ValueError("Different templates")
        a,b=({p[0]:p for p in rows} for rows in candidates)
        updated=[point(p,a.get(p[0]),b.get(p[0]),method) if p[0] not in tr["disputes"] else p
                 for p in tr["points"]]
        adjusted.append(dict(tr,points=updated))
    final,blocked=support.local(original,adjusted)
    if transport.pairs(final)-transport.pairs(original):
        raise ValueError("Introduced conflict")
    changes={tr["item_id"]:[p[0] for p,q in zip(tr["points"],old["points"],strict=True) if p!=q]
             for tr,old in zip(final,original,strict=True)}
    return dict(tracks=final,changes=changes,vetoes=blocked,
               new_jumps=sorted(jumps(final)-jumps(original)),lost_jumps=sorted(jumps(original)-jumps(final)))


def stamp(src):
    if load(src/"freeze.json")!=refresh.stamp():
        raise ValueError("Source mismatch")
    return dict(source=digest(src/"predictions.json"),plan=digest(HERE/"PLAN.md"),
           code=digest(Path(__file__)),reference=refresh.stamp(),support=digest(Path(support.__file__)))


def run(src,out):
    freeze=stamp(src)
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",freeze)
    for k in CASES:
        start=time.perf_counter()
        native=m.verified(full.HERE/"native",k)
        rates=m.verified(src,k)["rates"]
        experiments={name:modify(native["tracks"],rates,name) for name in METHODS}
        data=dict(arms=experiments,source_sha256=native["source_sha256"],elapsed_s=time.perf_counter()-start,
                  research_only=True,commercial_release=False,staff=None,placement=None,peak_bytes=memory())
        write(out/(k+".json"),data)
        print(k,data["elapsed_s"],data["peak_bytes"],flush=True)
    if freeze!=stamp(src):
        raise ValueError("Inputs changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
