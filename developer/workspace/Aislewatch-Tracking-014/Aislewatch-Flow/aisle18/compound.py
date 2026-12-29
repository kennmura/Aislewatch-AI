"""Frozen D18 plus a two-seed V18 reranking. Offline research, no staff actions."""
from collections import deque
from pathlib import Path
from threading import Event
import sys,time
import cv2 as cv
import numpy as np
from aisle16.follow import xyxy
from . import nano,diagnostic,seed,vote,repeat,flowlink
from .crossing import flow
from .replay import STUDY,CASES,inputs,digest,write,load,memory,frames,Surface,collisions
from .measure import output,compute,verified


def alternate(file,zones,end,events,kept,trees):
    pending = deque((f"flow-{i+1}",e) for i,e in enumerate(events) if f"flow-{i+1}" in kept)
    result = []
    buf = deque(maxlen=12)
    count = 0
    for t,im,_ in frames(file,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-.5-count/10)>1e-5:
            raise ValueError("Incomplete frame sequence")
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
        count+=1
        buf.append((t,im))
        while pending and t+1e-6>=pending[0][1]["end"]+.6:
            key,e = pending.popleft()
            candidates = seed.candidates(buf,e,front,base,trees)
            if not candidates:
                continue
            score,when,image,b,confidence = seed.choose(candidates,front.size,False)
            result.append(dict(item_id=key,proposal=e["seconds"],begin=max(0,when-4.5),
                    proposal_end=e["end"],seed_time=when,box=xyxy(b,image),
                    temporal=True,image_score=score,confidence=confidence))
    if pending or count!=(end-.5)*10:
        raise ValueError("Missing frames")
    return result


def analyze(file,zones,end,params,trees):
    start = time.perf_counter()
    raw = diagnostic.analyze(file,zones,end,params)
    if raw["no_seed"]:
        raise ValueError("Unseeded pickup in historical reproduction")
    kept = set(raw["retained"])
    events = sorted([e for e in raw["proposals"] if e["temporal"]],key=lambda e:e["end"])
    initial = []
    for track in raw["tracks"]:
        if track["item_id"] not in kept:
            continue
        t = track["seed_time"]
        box, = [p[1:5] for p in track["points"] if p[0]==t]
        initial.append(dict(item_id=track["item_id"],proposal=track["proposal"],begin=max(0,t-4.5),
                   proposal_end=track["proposal_end"],seed_time=t,box=box,temporal=True,
                   feature_seed=False))
    second = alternate(file,zones,end,events,kept,trees)
    if not len(second)==len(initial)==len(kept):
        raise ValueError("Missing seed in locked research replay")
    routes = []
    for seeds in [initial,second]:
        data = nano.replay(file,end,10,params,seeds)
        routes.append({r["item_id"]:r for r in data["tracks"]})
    retained = []
    for key in raw["retained"]:
        options = [v[key] for v in routes]
        i,scores = vote.choose(options,False)
        retained.append(dict(options[i],choice=i,selection_scores=scores))
    return dict(source_sha256=digest(file),marks=raw["marks"],tracks=retained,
                proposals=raw["proposals"],sampled=raw["retained"],peak_bytes=memory(),
                elapsed_s=time.perf_counter()-start,research_only=True,alerts=False,
                placement=None,staff=None,commercial_release=False)


def stamp():
    from aisle17 import link_eval,temporal
    from edge import pilot,pilot_features
    from . import replay,locator
    mods = [nano,diagnostic,seed,vote,repeat,flowlink,flow,replay,locator,
            link_eval,temporal,pilot,pilot_features]
    return dict(code=digest(Path(__file__)),model=nano.PIN[2],
                forest=digest(STUDY/"fit"/"weights.npz"),
                files={m.__name__:digest(Path(m.__file__)) for m in mods},
                plan=digest(STUDY/"COMPOUND-PLAN.md"),versions=[cv.__version__,np.__version__])


def run(media,models,out):
    cv.setNumThreads(1)
    receipt = stamp()
    if receipt["forest"]!="cf5c0539184e575a2a66d1cf6c003db1c3ff99402f7a65a9f40bb7ddcb413a0e":
        raise ValueError("Unexpected localizer")
    with np.load(STUDY/"fit"/"weights.npz",allow_pickle=False) as z:
        trees = z["patch"]
    params = nano.config(models,2)
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        file,zones = inputs(media,name)
        r = analyze(file,zones,end,params,trees)
        write(out/(name+".json"),r)
        print(name,len(r["tracks"]),r["elapsed_s"],r["peak_bytes"],flush=True)
    nano.config(models,2)
    if receipt!=stamp():
        raise ValueError("Modified inputs")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,key):
    if load(folder/"freeze.json")!=stamp():
        raise ValueError("Code or parameters changed")
    data = verified(folder,key)
    old = verified(STUDY/"rerun",key)
    if (data["marks"]!=old["marks"] or data["proposals"]!=old["proposals"] or
        data["sampled"]!=old["retained"]):
        raise ValueError("Trigger mismatch")
    picks = verified(STUDY/"vote",key)["picks"]["confidence2"]
    routes = vote.pools(key)
    if sorted(picks)!=sorted(r["item_id"] for r in data["tracks"]):
        raise ValueError("Changed trigger IDs")
    for r in data["tracks"]:
        name = r["item_id"]
        ref = picks[name]
        saved = routes[ref["method"]][name]
        if (vote.METHODS[r["choice"]]!=ref["method"] or r["points"]!=saved["points"] or
            r["proposal"]!=saved["proposal"] or r["selection_scores"]!=ref["scores"]):
            raise ValueError("Raw track reproduction failed")
    yield "compound",collisions(data["tracks"]),[r["proposal"] for r in data["tracks"]]


def score(folder,out):
    output(out,compute(lambda k:variants(folder,k)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
