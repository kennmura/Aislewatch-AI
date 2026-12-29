"""Q19. Independent localization agreement and timestamp-local collision veto."""
from collections import defaultdict
from pathlib import Path
import sys,time
import numpy as np
from aisle16.history import as_size
from aisle16.follow import iou
from aisle18 import vote,measure as m
from aisle18.replay import RUNS,CASES,digest,write,memory,load
from . import track,transport,correct
from .pairs import consensus

STUDY = RUNS/"support19"
METHODS = ("local_veto","path_vote","frame_vote","mixture")


def available(row):
    return {round(p[0]*10):p[1:5] for p in row["points"] if p[1] is not None}


def history(base,alternatives):
    key = base["item_id"]
    if key.startswith("flow-"):
        if base["choice"] not in (0,1):
            raise ValueError("Unknown seed")
        other = alternatives[0][vote.METHODS[1-base["choice"]]][key]
        if other["proposal"]!=base["proposal"]:
            raise ValueError("Different withdrawal")
        return [available(other)]
    suffix = key.split("-")[-1]
    others = [r for r in alternatives[1] if r["item_id"]!=key and
              r["item_id"].split("-")[-1]==suffix and r["proposal"]==base["proposal"]]
    if len(others)!=3:
        raise ValueError("Missing seed")
    return [available(t) for t in others]


def support(p,neighbors,n):
    values = [iou(as_size(p[1:5]),as_size(other[n])) for other in neighbors if n in other]
    return sum(values)/len(values) if values else None


def options(raw,adjusted,neighbors):
    if raw["item_id"]!=adjusted["item_id"]:
        raise ValueError("Changed ID")
    points,stats = [],[]
    first = round(raw["proposal"]*10)
    total = 0.
    for a,b in zip(raw["points"],adjusted["points"],strict=True):
        if a[0]!=b[0] or (a[1] is None)!=(b[1] is None):
            raise ValueError("Changed coverage")
        n = round(a[0]*10)
        if a[1] is None or a[0] in raw["disputes"]:
            stats.append((None,None))
            continue
        x,y = support(a,neighbors,n),support(b,neighbors,n)
        stats.append((x,y))
        if x is not None and first<=n<first+15:
            total+=y-x
    candidates = {tag:[] for tag in METHODS}
    for a,b,(x,y) in zip(raw["points"],adjusted["points"],stats,strict=True):
        active = x is not None
        candidates["local_veto"].append(b if a[0] not in raw["disputes"] else a)
        candidates["path_vote"].append(b if active and total>0 else a)
        candidates["frame_vote"].append(b if active and y>x else a)
        mix = a
        if active and a!=b:
            box = x*np.asarray(a[1:5])+(1-x)*np.asarray(b[1:5])
            mix = [a[0],*box.tolist(),a[-1]]
        candidates["mixture"].append(mix)
    return {tag:dict(raw,points=ps) for tag,ps in candidates.items()}


def local(prior,adjusted):
    if [a["item_id"] for a in prior]!=[a["item_id"] for a in adjusted]:
        raise ValueError("Changed paths")
    raw = transport.pairs(prior)
    excluded = set()
    while True:
        current = []
        for a,b in zip(prior,adjusted,strict=True):
            points = []
            for p,q in zip(a["points"],b["points"],strict=True):
                if p[0]!=q[0] or (p[1] is None)!=(q[1] is None):
                    raise ValueError("Broken coverage")
                points.append(p if (a["item_id"],p[0]) in excluded else q)
            current.append(dict(a,points=points))
        conflicts = transport.pairs(current)-raw
        if not conflicts:
            return track.inclusive(current,prior),sorted(excluded)
        new = {(item,t) for t,i,j in conflicts for item in (i,j)}
        if not new-excluded:
            raise ValueError("Unresolved dispute")
        excluded.update(new)


def stamp(fit,policy,raw,folder):
    return dict(code=digest(Path(__file__)),transport=transport.stamp(fit,policy,raw,folder),
            base=vote.stamp(),plan=digest(STUDY/"PLAN.md"))


def predict(k,fit,policy,raw,folder):
    start = time.perf_counter()
    a,b,times = transport.paths(k,fit,policy,raw,folder)
    data = m.verified(raw,k)
    alternatives = vote.pools(k),[tr for v in data["extras"].values() for tr in v]
    variants = {tag:[] for tag in METHODS}
    for initial,corrected in zip(a,b,strict=True):
        evidence = history(initial,alternatives)
        for name,row in options(initial,corrected,evidence).items():
            variants[name].append(row)
    grouped = {}
    for name,adjusted in variants.items():
        rows,blocked = local(a,adjusted)
        grouped[name] = dict(rows=rows,blocked=blocked)
    return dict(source_sha256=data["source_sha256"],times=times,variants=grouped,
              research_only=True,staff=None,placement=None,commercial_release=False,
              elapsed_s=time.perf_counter()-start,peak_bytes=memory())


def run(fit,policy,raw,folder,out):
    out.mkdir(exist_ok=False,parents=True)
    receipt = stamp(fit,policy,raw,folder)
    write(out/"freeze.json",receipt)
    for k in CASES:
        result = predict(k,fit,policy,raw,folder)
        write(out/(k+".json"),result)
        print(k,result["elapsed_s"],result["peak_bytes"],flush=True)
    if stamp(fit,policy,raw,folder)!=receipt:
        raise ValueError("Changed configuration")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(k,fit,policy,raw,folder,pred):
    if load(pred/"freeze.json")!=stamp(fit,policy,raw,folder):
        raise ValueError("Stale input")
    saved = m.verified(pred,k)
    original,updated,times = transport.paths(k,fit,policy,raw,folder)
    if times!=saved["times"] or list(saved["variants"])!=list(METHODS):
        raise ValueError("Changed detection list")
    yield "J19",original,times
    yield "G19",updated,times
    for name,record in saved["variants"].items():
        rows = record["rows"]
        if (transport.pairs(rows)-transport.pairs(original) or
            any(not set(a["disputes"])<=set(b["disputes"]) for a,b in zip(original,rows,strict=True))):
            raise ValueError("Altered collision history")
        yield name,rows,times


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
