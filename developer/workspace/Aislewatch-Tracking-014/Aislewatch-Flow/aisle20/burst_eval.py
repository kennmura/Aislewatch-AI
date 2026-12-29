"""Offline X20/Y20 retention check. The scoring adapter selects times only after Q19 froze."""
from pathlib import Path
from collections import defaultdict
from math import isfinite
import time,sys
import numpy as np
from aisle18.replay import CASES,ROOT,load,digest,memory,inputs,write
from aisle18 import measure as m
from aisle19 import full
from . import burst,texture,texture_eval


def arm(tr,indices):
    if tr is None:
        return None
    lookup={round(p[0]*10):p[1:5] for p in tr["points"]
            if p[1] is not None and p[0] not in tr["disputes"]}
    return [lookup[n] for n in indices] if all(n in lookup for n in indices) else None


def schedule(k,assigned,rivals):
    mapping={t["item_id"]:t for t in m.verified(full.HERE/"native",k)["tracks"]}
    labels=m.read(ROOT/(k+"-items.csv"))
    jobs=[]
    request=defaultdict(list)
    def add(group,case,first,other,last):
        row=dict(case=case,other=other,group=group,first=first,last=last)
        pair=burst.indices(first,last)
        if not pair:
            row["reason"]="overlapping bursts"
        else:
            sequence=[]
            for name,ns in zip((case,other),pair,strict=True):
                boxes=arm(mapping.get(assigned.get(name)),ns)
                if not boxes:
                    row["reason"]="no matched path" if name not in assigned else "observation missing or contested"
                    break
                sequence.extend((n,name,b) for n,b in zip(ns,boxes,strict=True))
            if "reason" not in row:
                for n,name,b in sequence:
                    request[n*3].append((name,n,b))
        jobs.append(row)
    for label in labels:
        name=label["case"]
        src=int(label["source_frame"])/30
        add("journey",name,src,name,int(label["carry_frame"])/30)
        for r in rivals:
            if name==r["case"]:
                t=int(r["last"].split("_")[-1])/30
                add("control",name,src,name,t)
                add("swapped",name,src,r["other"],t)
    return jobs,request


def summarize(rows,cut):
    report={}
    for group,n in (("journey",23),("control",4),("swapped",4)):
        members=[r for r in rows if r["group"]==group]
        if len(members)!=n or len({r["case"] for r in members})!=n:
            raise ValueError("Incorrect denominator")
        valid=[r for r in members if "reason" not in r]
        if any(set(r["scores"])!=set(cut) or not all(map(isfinite,r["scores"].values())) for r in valid):
            raise ValueError("Incomplete candidate")
        report[group]=dict(n=n,available=len(valid),
           accepted={k:sum(r["scores"][k]>=limit for r in valid) for k,limit in cut.items()},
           missing={r["case"]:r["reason"] for r in members if "reason" in r})
    return report


def stamp(fit):
    return dict(model=digest(fit/"frozen.json"),code=digest(Path(__file__)),
                reference=digest(texture.HERE/"crops.json"),base=texture_eval.receipt(burst.FIT))


def run(media,fit,out):
    texture.setup()
    start=time.perf_counter()
    before=stamp(fit)
    net,_=texture.restore(burst.FIT)
    trees,cut=burst.restore(fit)
    origin=load(texture.HERE/"crops.json")
    if origin["receipt"]!=before["base"]:
        raise ValueError("Changed control assignments")
    rivals=[r for r in origin["rows"] if r["group"]=="rival"]
    assigned={r["case"]:r["candidate"] for r in m.read(full.HERE/"scores"/"links.csv")
              if r["variant"]=="native" and r["five_point"]=="1"}
    if set(assigned)!=set(load(full.HERE/"scores"/"sensitivity.json")["cases"]["native"]["primary"]):
        raise ValueError("Assigned paths changed")
    rows=[]
    for k,(end,_) in CASES.items():
        video,_=inputs(media,k)
        jobs,req=schedule(k,assigned,rivals)
        chips=texture_eval.extract(video,req,end)
        for r in jobs:
            if "reason" not in r:
                u,v=burst.indices(r["first"],r["last"])
                a=[chips[r["case"],n] for n in u]
                b=[chips[r["other"],n] for n in v]
                f=burst.inputs(net,np.array([[a,b,b]]))
                r["scores"]={key:float(z[0,0]) for key,z in burst.scores(trees,f).items()}
            rows.append(r)
        del chips
    report=summarize(rows,cut)
    if stamp(fit)!=before:
        raise ValueError("Inputs changed")
    write(out,dict(research_only=True,qualification=False,placement=None,staff=None,totals=report,
            rows=rows,cut=cut,receipt=before,elapsed_s=time.perf_counter()-start,peak_bytes=memory()))
    print(report)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
