"""Reproduce deterministic software outcomes. There is no recognition score."""
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import platform
import cv2 as cv
import numpy as np

from aisle18.placement import Zone
from aisle18.placement.compare import A, B, BLUE
from . import reconcile
from .fixtures import SOURCE, SHELVES, SAME, path, raw, flow, stream, bins, pair


def cases():
    p = path()
    # Names are internal flow hypotheses. Expected values refer to additional
    # genuine episodes and reopen transitions in these generated scenarios.
    for name,xs,index in (("same",SAME,16),("different",SHELVES,15)):
        for reverse in (False,True):
            q = path(xs,reverse=reverse)
            yield f"{name}_shelf_{int(reverse)}", pair(q,index), stream(q), (A,B), ["b"], []
    q = path(y=.72,color=BLUE,reverse=True)
    two = raw(flow("a",p),flow("b",p,15),flow("c",q),flow("d",q,15))
    yield "two_simultaneous",two,stream(p,q),(A,B),["b","d"],[]
    frames = stream(p,q)
    frames[13] = replace(frames[13],blocked=(p[13].box,))
    yield "only_one_visible",two,frames,(A,B),["d"],[]
    for index,edit,name in (
        (8,dict(products=(replace(p[8],hand=None),)),"unknown_release"),
        (10,dict(blocked=(p[10].box,)),"blocked_interior"),
        (13,dict(products=()),"missing_after_rest"),
        (14,dict(blocked=None),"unknown_coverage"),
        (14,dict(products=(p[14],p[14])),"ambiguous_regrasp")):
        frames = stream(p)
        frames[index] = replace(frames[index],**edit)
        yield name,pair(p),frames,(A,B),[],[]
    for name,q in (
        ("still_held",path(held=set(range(21)))),
        ("insufficient_rest",path(held=set(range(8))|set(range(12,21)))),
        ("inside_shelf_motion",path(SHELVES[:15]+[.91,.92,.92,.91,.92])),
        ("appearance_switch",p[:14]+tuple(replace(o,appearance=BLUE) for o in p[14:]))):
        yield name,pair(q),stream(q),(A,B),[],[]
    yield "carried_in_only",raw(flow("b",p,15),incoming=["b"]),stream(p),(A,B),[],[]
    for typ in ("basket","cart"):
        data,samples,zones = bins(typ)
        yield typ+"_withdrawal",data,samples,zones,[],["a"]
        samples[12] = replace(samples[12],blocked=None)
        yield typ+"_blocked",data,samples,zones,[],[]


def transforms():
    """Mirror, resize, translate or exchange image axes. Fixed generation seed."""
    random = np.random.default_rng(19027)
    for i in range(32):
        sx,sy = random.uniform(.4,.95,2)
        dx,dy = random.uniform(0,1-sx),random.uniform(0,1-sy)
        def warp(box):
            l,t,r,b = box
            if i&1:
                l,r = 1-r,1-l
            if i&2:
                t,b = 1-b,1-t
            if i&4:
                l,t,r,b = t,l,b,r
            return (dx+sx*l,dy+sy*t,dx+sx*r,dy+sy*b)
        zones = tuple(Zone(z.id,z.kind,warp(z.box)) for z in (A,B))
        for xs,index in ((SAME,16),(SHELVES,15)):
            p = tuple(replace(o,box=warp(o.box)) for o in path(xs))
            data = pair(p,index)
            samples = stream(p)
            for blocked in (False,True):
                if blocked:
                    samples[index-1] = replace(samples[index-1],blocked=None)
                result = reconcile(data,zones,samples,source_sha256=SOURCE)
                expected = ["a"] if blocked else ["a","b"]
                if result["retained"]!=expected:
                    raise AssertionError((i,index,blocked))
                yield blocked


def report():
    rows = {}
    for name,data,frames,zones,new,removed in cases():
        result = reconcile(data,zones,frames,source_sha256=SOURCE)
        restored = sorted(result["fresh"])
        reopened = sorted(r["flow"] for r in result["removals"])
        if (restored!=new or reopened!=removed or
                set(result["retained"])!=set(data["retained"])|set(new)):
            raise ValueError("Regression in "+name)
        rows[name] = dict(d18=data["retained"],r19=result["retained"],
                          restored=restored,reopened=reopened)
    blocked = list(transforms())
    app = Path(__file__).resolve().parents[2]
    paths = list((app/"aisle19"/"repeat").glob("*.py"))
    paths += [app/p for p in ("aisle18/replay.py","aisle18/repeat.py",
              "aisle18/placement/__init__.py","aisle18/placement/compare.py",
              "aisle17/journey.py","aisle16/placement16.py","aisle16/history.py","aisle16/follow.py")]
    return dict(status="NO-GO",research_only=True,commercial_metrics=None,
                data="Generated product observations only, no camera footage.",
                cases=rows,layout_checks=dict(seed=19027,visible=blocked.count(False),
                                              blocked=blocked.count(True)),
                files={p.relative_to(app).as_posix():sha256(p.read_bytes()).hexdigest()
                       for p in sorted(paths)},
                versions=dict(python=platform.python_version(),opencv=cv.__version__,numpy=np.__version__))


if __name__=="__main__":
    print(json.dumps(report(),indent=2,sort_keys=True))
