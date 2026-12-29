"""F20. Single computation of identical visual hypotheses with two history bounds."""
from pathlib import Path
from unittest.mock import patch
from threading import Event
import sys,time,math
from aisle18 import nano,repeat,flowlink,compound,vote
from aisle18.crossing import flow
from aisle18.replay import RUNS,digest,write,load,CASES
from aisle19 import full,quality,shape


HERE=RUNS/"fast20"


def trim(tr,start):
    if not math.isfinite(start) or start<tr["begin"]:
        raise ValueError("Insufficient history")
    seed=tr["seed_time"]
    points=[p for p in tr["points"] if p[0]>=min(seed,start-.50)]
    if not any(p[0]==seed and p[1] is not None for p in points):
        raise ValueError("Seed missing")
    return dict(tr,points=points,begin=start)


def same_payload(a,b):
    def payload(d):
        return {k:v for k,v in d.items() if k not in {"elapsed_s","peak_bytes"}}
    return payload(a)==payload(b)


def strong(file,zones,end,params,trees):
    proposals=flow.replay(file,zones,end,Event())["proposals"]
    events=[e for e in proposals if e["temporal"]]
    seeds,missing=flowlink.localize(file,zones,events,end)
    if missing:
        raise ValueError("Unseeded event")
    mapping={s["item_id"]:s for s in seeds}
    if len(mapping)!=len(seeds):
        raise ValueError("Repeated seed id")
    wide=[dict(s,begin=min(s["begin"],max(0,s["seed_time"]-4.5))) for s in seeds]
    tracks=nano.replay(file,end,10,params,wide)["tracks"]
    raw=[trim(r,mapping[r["item_id"]]["begin"]) for r in tracks]
    marks=repeat.flags(file,zones,end,raw)["marks"]
    keep=[key for key in mapping if not marks[key]["earlier"] and not marks[key]["carried_in"]]
    original={}
    for tr in tracks:
        key=tr["item_id"]
        if key in keep:
            row=trim(tr,max(0,tr["seed_time"]-4.5))
            row.pop("image_score")
            original[key]=dict(row,feature_seed=False)
    alt=compound.alternate(file,zones,end,events,set(keep),trees)
    other={r["item_id"]:r for r in nano.replay(file,end,10,params,alt)["tracks"]}
    pool=dict(zip(vote.METHODS[:2],(original,other),strict=True))
    chosen=[]
    for key in keep:
        options=[route[key] for route in pool.values() if key in route]
        i,scores=vote.choose(options,False)
        chosen.append(dict(options[i],choice=i,selection_scores=scores))
    base=dict(proposals=proposals,tracks=chosen,marks=marks)
    return base,pool,raw,keep


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),
             full=full.inventory(shape.STUDY/"fit2",quality.STUDY/"fit","native"),
             study_only=True,staff=None,release=False)


def run(media,models,out):
    receipt=stamp()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    records=iter(CASES)
    def measured(file,zones,end,params,trees):
        k=next(records)
        start=time.perf_counter()
        base,pool,raw,keep=strong(file,zones,end,params,trees)
        elapsed=time.perf_counter()-start
        write(out/(k+"-strong.json"),dict(source_sha256=digest(file),base=base,raw=raw,keep=keep,
              elapsed_s=elapsed,initial_replays=len(raw),saved_replays=len(keep),research_only=True))
        print(k,len(keep),elapsed,flush=True)
        return base,pool
    with patch.object(full,"timing",measured):
        full.run(media,models,shape.STUDY/"fit2",quality.STUDY/"fit",out/"native")
    if next(records,None) or stamp()!=receipt:
        raise ValueError("Incomplete or changed trial")
    write(out/"predictions.json",{k:digest(out/(k+"-strong.json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
