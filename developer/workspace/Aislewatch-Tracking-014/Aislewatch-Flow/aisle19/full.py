"""Q19 integration from pixels and model assets. Offline, single-worker development only."""
from pathlib import Path
from contextlib import ExitStack
from itertools import chain
from unittest.mock import patch
import sys,time
import cv2 as cv
import numpy as np
from aisle18 import (compound,nano,diagnostic,flowlink,repeat,seed,vote)
from aisle18.crossing import flow
from aisle18.replay import CASES,RUNS,STUDY,digest,write,load,memory,inputs
from . import shape,quality,correct,refine,joint,boundary,combine,support,track
from .pairs import body,consensus,isolate

HERE = RUNS/"full19"


def inventory(fit,policy,mode):
    if mode not in ("native","reduced"):
        raise ValueError("Unknown detail control")
    return dict(code=digest(Path(__file__)),joint=joint.stamp(),quality=quality.stamp(fit),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (correct,refine,combine,support,consensus,track)},
                policy=digest(policy/"policy.npz"),config=digest(policy/"operating.json"),
                plan=digest(HERE/"PLAN.md"),mode=mode)


def timing(file,zones,end,params,trees):
    # Reuse original multi-pass detector, keeping both independent seeds for each retained proposal.
    raw = diagnostic.analyze(file,zones,end,params)
    if raw["no_seed"]:
        raise ValueError("Cannot certify complete strong initialization")
    kept = set(raw["retained"])
    events = sorted([e for e in raw["proposals"] if e["temporal"]],key=lambda e:e["end"])
    initial = []
    for row in raw["tracks"]:
        if row["item_id"] in kept:
            t = row["seed_time"]
            box, = [p[1:5] for p in row["points"] if p[0]==t]
            initial.append(dict(item_id=row["item_id"],proposal=row["proposal"],begin=max(0,t-4.5),
                  proposal_end=row["proposal_end"],seed_time=t,box=box,temporal=True,feature_seed=False))
    other = compound.alternate(file,zones,end,events,kept,trees)
    paths = {}
    for name,candidates in zip(vote.METHODS[:2],(initial,other),strict=True):
        tracks = nano.replay(file,end,10,params,candidates)["tracks"]
        paths[name] = {r["item_id"]:r for r in tracks}
    chosen = []
    for key in raw["retained"]:
        options = [routes[key] for routes in paths.values() if key in routes]
        if not options:
            raise ValueError("Missing strong path")
        choice,scores = vote.choose(options,False)
        chosen.append(dict(options[choice],choice=choice,selection_scores=scores))
    return dict(proposals=raw["proposals"],tracks=chosen,marks=raw["marks"]),paths


def analyze(file,zones,end,params,trees,net,policy,cut):
    start = time.perf_counter()
    base,pool = timing(file,zones,end,params,trees)
    print("Strong tracks",len(base["tracks"]),time.perf_counter()-start,flush=True)
    weak = body.analyze(file,zones,base["proposals"],end,params)
    extras,pairs,times = joint.alternatives(file,zones,end,params,trees,base,weak)
    chosen = combine.choose(dict(extras=extras,pairs=pairs))
    initial,cuts = boundary.exclusive(base["tracks"]+chosen)
    times = [tr["proposal"] for tr in base["tracks"]]+times
    inputs,keys = track.patches(file,end,initial)
    if not keys:
        return dict(source_sha256=digest(file),times=times,tracks=[],elapsed_s=time.perf_counter()-start,
                    peak_bytes=memory(),research_only=True,staff=None,placement=None,commercial_release=False)
    x,d = quality.features(net,inputs,keys)
    decision = correct.choose(initial,keys,x,d,policy,cut)
    offsets = dict(zip(keys,d,strict=True))
    alternatives = pool,list(chain.from_iterable(extras.values()))
    result = []
    for row in initial:
        name = row["item_id"]
        if name not in decision["modified"] or (name.startswith("flow-") and
                not all(name in pool[tag] for tag in vote.METHODS[:2])):
            result.append(row)
            continue
        points = []
        for p in row["points"]:
            if p[1] is not None:
                # Persisted G19 displacements are serialized as doubles.
                b = refine.corrected(p[1:5],np.asarray(offsets[name,round(p[0]*10)],dtype=float))
                if b[0] is not None:
                    p = [p[0],*b,p[5]]
            points.append(p)
        choices = support.options(row,dict(row,points=points),support.history(row,alternatives))
        result.append(choices["path_vote"])
    final,blocked = support.local(initial,result)
    return dict(source_sha256=digest(file),times=times,tracks=final,cuts=cuts,blocked=blocked,
                pairs=pairs,weak_ids=[r["item_id"] for r in chosen],modified=decision["modified"],
                elapsed_s=time.perf_counter()-start,peak_bytes=memory(),research_only=True,
                alerts=False,staff=None,placement=None,commercial_release=False)


def run(media,models,fit,policy,out):
    shape.setup()
    receipt = inventory(fit,policy,out.name)
    if (receipt["joint"]["base"]["forest"]!="cf5c0539184e575a2a66d1cf6c003db1c3ff99402f7a65a9f40bb7ddcb413a0e" or
        load(policy/"freeze.json")!=receipt["quality"]):
        raise ValueError("Model provenance changed")
    for p,h in load(policy/"manifest.json")["sha256"].items():
        if digest(policy/p)!=h:
            raise ValueError("Incorrect policy")
    net,_,_ = shape.restore(fit)
    with np.load(STUDY/"fit"/"weights.npz",allow_pickle=False) as z:
        trees = z["patch"]
    with np.load(policy/"policy.npz",allow_pickle=False) as f:
        forest = dict(f)
    cut = load(policy/"operating.json")["cut"]
    params = nano.config(models,2)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    with ExitStack() as state:
        if out.name=="reduced":
            # These imports own every decoder reference. Never alter archived files or decoded times.
            for module in (flow,flowlink,nano,repeat,compound,body,joint,track):
                state.enter_context(patch.object(module,"frames",diagnostic.low_detail))
        for k,(end,_) in CASES.items():
            path,zones = inputs(media,k)
            result = analyze(path,zones,end,params,trees,net,forest,cut)
            write(out/(k+".json"),result)
            print(k,"tracks",len(result["tracks"]),"triggers",len(result["times"]),
                  result["elapsed_s"],result["peak_bytes"],flush=True)
    nano.config(models,2)
    if inventory(fit,policy,out.name)!=receipt:
        raise ValueError("Changed files")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
