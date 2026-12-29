"""Check exclusive pixels before comparing observed or reversed assignments."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from . import contest as c, contest_score as cs, exclusive as e
from aisle18.replay import CASES,digest,load,write
from aisle18 import measure
from aisle19 import full


def check(pred):
    base=cs.summarize(e.BASE)
    if load(c.HERE/"scores.json")!=base or load(pred/"contract.json")!=e.stamp():
        raise ValueError("Reference changed")
    files=load(pred/"predictions.json")
    if files["commercial_release"] is not False or files["files"]!={name:digest(pred/(name+".json"))
            for name in ["additional",*CASES]}:
        raise ValueError("Changed results")
    cut=load(c.FIT/"frozen.json")["cut"]["learned"]
    rows=load(pred/"additional.json")
    if len(rows)!=len(e.SEEDS)*len(e.MODES):
        raise ValueError("Family count")
    extra={tag:cs.stats([cs.checked(r,cut) for r in rows[j::len(e.MODES)]]) for j,tag in enumerate(e.MODES)}
    links={r["case"]:(Path(r["file"]).stem,r["candidate"])
           for r in measure.read(full.HERE/"scores"/"links.csv") if r["variant"]=="native" and r["five_point"]=="1"}
    results={}
    steps={}
    for source in CASES:
        old=load(e.BASE/(source+".json"))
        new=load(pred/(source+".json"))
        if {k:v for k,v in old.items() if k!="rows"}!={k:v for k,v in new.items() if k!="rows"}:
            raise ValueError("Source changed")
        shape=tuple(new["shape"])
        paths=measure.verified(full.HERE/"native",source)["tracks"]
        jobs,_=e.schedule(paths,shape)
        counts=Counter()
        for prior,row,(t,keys,boxes,picked) in zip(old["rows"],new["rows"],jobs,strict=True):
            if (row["tick"]!=t or tuple(row["products"])!=keys or
                    row["scale"]!=(picked[0] if picked else None) or ("reason" in row)==bool(picked)):
                raise ValueError("Invalid temporal join")
            if picked:
                if not np.array_equal(c.motion(boxes,shape),row["motion"]):
                    raise ValueError("Center changed")
                if picked[0]==1. and {k:v for k,v in row.items() if k!="scale"}!=prior:
                    raise ValueError("Unchanged observations disagree")
                for full_pair,inner_pair in zip(boxes,picked[1],strict=True):
                    for i in (0,1):
                        l,u,r,d=e.rect(inner_pair[i],shape)
                        a,b,x,y=e.rect(full_pair[1-i],shape)
                        if (r-l<4 or d-u<4 or (max(a,l)<min(x,r) and max(b,u)<min(y,d))):
                            raise ValueError("Shared native pixels")
            counts[str(row["scale"])]+=1
            steps[source,t,keys]=cs.checked(row,cut)
        results[source]=dict(counts)
    pairs={}
    windows={}
    source_ref=load(c.z.HERE/"sequences.json")
    for r in source_ref["rows"]:
        name=r["case"]
        if name not in links:
            continue
        k,item=links[name]
        start,end=[round(r[key]*10) for key in ("first","last")]
        if r["group"]=="swapped":
            other,alt=links[r["other"]]
            if other!=k:
                raise ValueError("Cross-recording pair")
            pairs[name]=steps[k,end,tuple(sorted([item,alt]))]
        if r["group"]=="journey":
            all_votes=[v for (src,t,keys),v in steps.items() if k==src and start<t<=end and item in keys]
            if len(all_votes)!=base["journeys"][name]["steps"]:
                raise ValueError("Exposure mismatch")
            windows[name]=cs.stats(all_votes)
    if set(pairs)!=set(base["paired"]) or set(windows)!=set(base["journeys"]):
        raise ValueError("Incomplete paired trial")
    summary={}
    for arm in c.ARMS:
        lost=[key for key,value in windows.items() if value[arm]["reversed"] or value[arm]["pending"]]
        old=set(base["impact"][arm]["conflict"]+base["impact"][arm]["pending"])
        summary[arm]=dict(unresolved=lost,remaining=len(windows)-len(lost),recovered=sorted(old-set(lost)),
                          new_loss=sorted(set(lost)-old),original_misses=base["unmatched"])
    return dict(counts=results,additional=extra,paired=pairs,paired_counts=cs.stats(list(pairs.values())),
                impacts=summary,journeys=windows,code=digest(Path(__file__)),evidence=digest(pred/"predictions.json"),
                commercial_release=False,staff=None,placement=None)


if __name__=="__main__":
    p,out=map(Path,sys.argv[1:])
    proof=check(p)
    write(out,proof)
    for k in ("counts","additional","paired_counts","impacts"):
        print(k,proof[k])
