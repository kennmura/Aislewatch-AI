"""Separate, post-inference spatial fidelity checks on the generator's known object."""
import sys
from pathlib import Path
from aisle16.follow import iou
from aisle16.history import as_size
from aisle18.replay import load,write,digest
from . import imports


def target(tag,t):
    # Independently piecewise-linear physical center of the printed rectangle.
    shelf=tag=="shelf"
    dest=(350,75 if shelf else 244)
    line=[(2.,(129,75)),(2.36,(133,142)),(3.,(212,212)),(4.,(252,225)),
          (4.9,dest),(6.,dest)]
    if tag=="removal":
        line.extend([(7.,(246,172)),(8.,(315,76))])
    x,y=line[-1][1]
    for (a,u),(b,v) in zip(line,line[1:]):
        if t<=b:
            f=max(0,(t-a)/(b-a))
            x,y=(round(i*(1-f)+j*f) for i,j in zip(u,v))
            break
    return ((x-11)/480,(y-13)/320,23/480,26/320)


def spatial(tag,d,clock):
    if tag=="quiet":
        return dict(triggers=len(d["times"]))
    end=8.5 if tag=="removal" else 5.5
    table={}
    for r in d["tracks"]:
        observations=[]
        for p in r["points"]:
            t=clock(p[0])
            if not 2.-1e-7<=t<=end+1e-7:
                continue
            overlap=0 if p[1] is None or p[0] in r["disputes"] else iou(as_size(p[1:5]),target(tag,t))
            observations.append([t,overlap])
        hit=lambda t:max((v for time,v in observations if abs(t-time)<=.10000001),default=0.)
        table[r["item_id"]]=dict(points=observations,hits=sum(v>=.3 for _,v in observations),
          observed=len(observations),start=hit(2.),carry=hit(3.5),rest=hit(5.4),
          after_removal=hit(8.4) if tag=="removal" else None)
    return dict(triggers=len(d["times"]),expected_ticks=round(10*(end-2))+1,by_item=table)


def read(src):
    if load(src/"freeze.json")!=imports.stamp():
        raise ValueError("Changed controls")
    tasks={r[0] for r in imports.SHOTS}
    files=load(src/"predictions.json")
    if set(files)!=tasks:
        raise ValueError("Missing inputs")
    result={}
    for key,h in files.items():
        p=src/(key+".json")
        if digest(p)!=h:
            raise ValueError("Changed input")
        d=load(p)
        if d["commercial_release"] is not False or d["staff"] is not None or d["placement"] is not None:
            raise ValueError("Operational field")
        if d["status"]=="unavailable":
            result[key]={"reason":d["reason"]}
        else:
            if key not in ("shelf","basket","removal","quiet"):
                raise ValueError("Unexpected admission")
            result[key]=spatial(key,d,float)
    return dict(generated_only=True,records=result,code=digest(Path(__file__)),index=digest(src/"predictions.json"))


if __name__=="__main__":
    pred,out=map(Path,sys.argv[1:])
    r=read(pred)
    write(out,r)
    for k,v in r["records"].items():
        print(k,v.get("reason"),[(a["hits"],a["observed"],a["rest"],a["after_removal"]) for a in v.get("by_item",{}).values()])
