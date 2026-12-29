"""Score previously frozen pair competitions. Selection information is restricted to this file."""
from pathlib import Path
import sys
import numpy as np
from . import contest as c
from aisle18.replay import CASES,ROOT,digest,write,load
from aisle18 import measure
from aisle19 import full
from aisle21 import transition_eval as ev


def checked(row,cut):
    if "reason" in row:
        if row["reason"]!="incomplete_or_overlap" or "motion" in row or "visual" in row:
            raise ValueError("Unsupported vote")
        votes=c.combine(0,0)
    else:
        v=row["visual"]
        if not np.all((np.array(v)>=0)&(np.array(v)<=1)):
            raise ValueError("Invalid appearance score")
        votes=c.combine(c.vote(row["motion"]),c.vote(v,cut))
    if votes!=row["votes"] or row["reversed"]!={k:-v for k,v in votes.items()}:
        raise ValueError("Changed decision")
    return votes


def stats(votes):
    return {a:dict(supported=sum(v[a]==1 for v in votes),reversed=sum(v[a]==-1 for v in votes),
                   pending=sum(v[a]==0 for v in votes)) for a in c.ARMS}


def summarize(pred):
    if load(pred/"freeze.json")!=c.stamp():
        raise ValueError("Model mismatch")
    receipt=load(pred/"predictions.json")
    if receipt["commercial_release"] is not False or receipt["files"]!={
            k:digest(pred/(k+".json")) for k in ["generated",*CASES]}:
        raise ValueError("Changed predictions")
    _,cut=c.z.restore(c.FIT)
    gen=[checked(r,cut["learned"]) for r in load(pred/"generated.json")]
    if len(gen)!=len(c.MODES)*len(c.SEEDS):
        raise ValueError("Generated count")
    by_mode={name:stats(gen[i::len(c.MODES)]) for i,name in enumerate(c.MODES)}
    history={}
    totals={}
    source={}
    for k in CASES:
        raw=load(pred/(k+".json"))
        original=measure.verified(full.HERE/"native",k)
        if raw["source"]!=original["source_sha256"] or raw["placement"] is not None or raw["staff"] is not None:
            raise ValueError("Source mismatch")
        todo,_=c.competition(original["tracks"])
        votes=[]
        for (n,keys,boxes),r in zip(todo,raw["rows"],strict=True):
            if n!=r["tick"] or keys!=tuple(r["products"]) or c.allowed(boxes)==("reason" in r):
                raise ValueError("Competition mismatch")
            if c.allowed(boxes) and not np.array_equal(c.motion(boxes,raw["shape"]),np.array(r["motion"])):
                raise ValueError("Motion mismatch")
            v=checked(r,cut["learned"])
            votes.append(v)
            history[k,n,keys]=v
        totals[k]=stats(votes)
        for row in measure.read(ROOT/(k+"-items.csv")):
            source[row["case"]]=k
    ref=load(c.z.HERE/"sequences.json")
    if ev.validate(ref["rows"],cut)!=ref["totals"]:
        raise ValueError("Reference mismatch")
    links={r["case"]:r["candidate"] for r in measure.read(full.HERE/"scores"/"links.csv")
              if r["variant"]=="native" and r["five_point"]=="1"}
    unaligned=[]
    cases={}
    tests={}
    for entry in ref["rows"]:
        key=entry["case"]
        k=source[key]
        if entry["group"]=="swapped":
            other=entry["other"]
            if source[other]!=k or key not in links or other not in links:
                raise ValueError("Cross-case assignment")
            pair=tuple(sorted([links[key],links[other]]))
            tests[key]=history[k,round(entry["last"]*10),pair]
        if entry["group"]!="journey":
            continue
        if key not in links:
            unaligned.append(key)
            continue
        start,end=[round(entry[x]*10) for x in ("first","last")]
        v=[val for (file,t,pair),val in history.items() if file==k and start<t<=end and links[key] in pair]
        cases[key]=dict(steps=len(v),votes=stats(v))
    if (len(unaligned)+len(cases)!=23 or set(links)!=set(cases) or len(tests)!=4):
        raise ValueError("Denominator mismatch")
    impact={}
    for a in c.ARMS:
        no_competition=[k for k,r in cases.items() if not r["steps"]]
        contested=[k for k,r in cases.items() if r["votes"][a]["reversed"]]
        unresolved=[k for k,r in cases.items() if k not in contested and r["votes"][a]["pending"]]
        impact[a]=dict(no_competition=no_competition,conflict=contested,pending=unresolved,
                  remaining=len(cases)-len(contested)-len(unresolved),all_journeys=23)
    return dict(generated=by_mode,raw=totals,journeys=cases,impact=impact,unmatched=unaligned,
           paired=tests,paired_counts=stats(list(tests.values())),code=digest(Path(__file__)),
           source=digest(pred/"predictions.json"),scoring_only=digest(c.z.HERE/"sequences.json"),
           commercial_release=False,staff=None,placement=None)


if __name__=="__main__":
    p,out=map(Path,sys.argv[1:])
    score=summarize(p)
    write(out,score)
    print(score["generated"])
    print(score["impact"])
    print(score["paired_counts"])
