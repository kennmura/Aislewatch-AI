"""Reproducible generated comparisons. Never run a camera or detector."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import platform
from aisle18.placement import Zone
from . import inspect, CHECKS, _compare
from .fixtures import Example, SOURCE, baseline, bins, examples, shade


def extra():
    for typ in ("basket","cart"):
        data,frames,zones=bins(typ)
        frames[11]=replace(frames[11],products=shade(frames[11].products,[0]))
        yield Example("lookalike_withdrawn_"+typ,typ,data,zones,tuple(frames))


def summarize(r):
    flow=r["flows"]["a"]
    kind=flow["events"][0]["kind"] if flow["events"] else "open"
    return [kind,len(r["recovered"]),len(r["removals"])]


def transform(example,seed):
    rng=Random(20031+seed)
    sx,sy=rng.uniform(.4,.95),rng.uniform(.4,.95)
    u,v=rng.random()*(1-sx),rng.random()*(1-sy)
    def warp(rect):
        l,t,r,b=rect
        if seed&1:
            l,r=1-r,1-l
        if seed&2:
            t,b=1-b,1-t
        if seed&4:
            l,t,r,b=t,l,b,r
        return (u+sx*l,v+sy*t,u+sx*r,v+sy*b)
    def zone(z):
        return Zone(z.id,z.kind,warp(z.box))
    data=deepcopy(example.data)
    for tr in data["tracks"]:
        for p in tr["points"]:
            p[1:5]=warp(p[1:5])
    frames=[]
    for f in example.frames:
        frames.append(replace(f,products=tuple(replace(o,box=warp(o.box)) for o in f.products),
                              mobile=tuple(map(zone,f.mobile)) if f.mobile is not None else None,
                              blocked=tuple(map(warp,f.blocked)) if f.blocked is not None else None))
    return replace(example,data=data,zones=tuple(map(zone,example.zones)),frames=tuple(frames))


def control(e):
    current=inspect(*e.inputs(),source_sha256=SOURCE)
    outs={k:_compare(*e.inputs(),SOURCE,None,CHECKS-{k}) for k in sorted(CHECKS)}
    return dict(expected=[e.expected,e.repeats,e.removals],incumbent=baseline(e),
                strict=summarize(current),outcome=current["flows"],
                **{"without_"+k:summarize(v) for k,v in outs.items()})


def report():
    cases={e.name:control(e) for e in examples()}
    later={e.name:control(e) for e in extra()}
    counts={}
    for method in ("incumbent","strict",*("without_"+k for k in sorted(CHECKS))):
        tally=Counter()
        for row in cases.values():
            actual,expected=row[method],row["expected"]
            if expected[0]=="open":
                tally["false_closure" if actual[0]!="open" else "correct_open"]+=1
            else:
                tally["correct_placement" if actual[0]==expected[0] else "placement_missed"]+=1
            for idx,name in enumerate(("repeat","removal"),1):
                tally["extra_"+name]+=max(0,actual[idx]-expected[idx])
                tally["correct_"+name]+=min(actual[idx],expected[idx])
        counts[method]=dict(tally)
    checks,disagreements=0,[]
    for e in examples():
        for seed in range(8):
            transformed=transform(e,seed)
            actual=summarize(inspect(*transformed.inputs(),source_sha256=SOURCE))
            checks+=1
            if actual!=cases[e.name]["strict"]:
                disagreements.append([e.name,seed,actual])
    app=Path(__file__).resolve().parents[2]
    paths=[Path(__file__).parent/name for name in ("__init__.py","fixtures.py","compare.py")]
    paths+=[app/n for n in ("aisle19/repeat/__init__.py","aisle19/repeat/fixtures.py",
                            "aisle18/placement/__init__.py","aisle18/placement/compare.py",
                            "aisle17/journey.py","aisle16/placement16.py")]
    return dict(status="NO-GO",data="Generated observations only",commercial_metrics=None,
                python=platform.python_version(),cases=cases,totals=counts,
                extra_challenges=later,layout_checks=checks,disagreements=disagreements,
                files={p.relative_to(app).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
