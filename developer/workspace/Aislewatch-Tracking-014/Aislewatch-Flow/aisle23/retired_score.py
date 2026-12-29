"""Reconcile the historical diagnostic only after all R23 decisions were saved."""
from pathlib import Path
from collections import Counter
import sys
from . import retired as r
from aisle22 import exclusive_score as prior
from aisle18.replay import CASES,load,digest,write
from aisle18 import measure
from aisle19 import full

OUT=r.HERE/"pred"
ARMS=("E22","measured","recovery")


def compare(a,v):
    old=a["votes"]["both"]
    visual=a["votes"]["visual"]
    observed=r.e.c.combine(v,visual)["both"]
    return dict(E22=old,measured=observed,recovery=old if old else observed)


def evidence():
    manifest=load(OUT/"predictions.json")
    if (manifest["commercial_release"] is not False or load(OUT/"freeze.json")!=r.specification()
           or manifest["files"]!={k:digest(OUT/(k+".json")) for k in CASES}):
        raise ValueError("Prediction mismatch")
    old=prior.check(r.OLD)
    if old!=load(r.e.HERE/"scores.json"):
        raise ValueError("Invalid prior evidence")
    steps={}
    reasons=Counter()
    for k in CASES:
        base=load(r.OLD/(k+".json"))
        measured=load(OUT/(k+".json"))
        if (measured["source"]!=base["source"] or measured["frames"]!=CASES[k][0]*30
              or measured["staff"] is not None or measured["placement"] is not None):
            raise ValueError("Incomplete source")
        for a,b in zip(base["rows"],measured["rows"],strict=True):
            key=(k,b["tick"],tuple(b["products"]))
            if (b["tick"]!=a["tick"] or b["products"]!=a["products"] or key in steps or
                type(b["vote"]) is not int or b["vote"] not in (-1,0,1) or
                bool(b["vote"])!=(b["reason"]=="agreed") or
                (a["scale"] is None)!=(b["reason"]=="unavailable")):
                raise ValueError("Mismatched pair")
            steps[key]=compare(a,b["vote"])
            reasons[b["reason"]]+=1
    links={x["case"]:(Path(x["file"]).stem,x["candidate"]) for x in
           measure.read(full.HERE/"scores"/"links.csv") if x["variant"]=="native" and x["five_point"]=="1"}
    if len(links)!=19 or len(steps)!=831:
        raise ValueError("Changed universe")
    trials=load(r.e.c.z.HERE/"sequences.json")
    paired={}
    journeys={}
    for case in trials["rows"]:
        name=case["case"]
        if name not in links:
            continue
        source,item=links[name]
        start,end=[round(case[key]*10) for key in ("first","last")]
        if case["group"]=="swapped":
            other,alternate=links[case["other"]]
            if other!=source:
                raise ValueError("Different recordings")
            paired[name]=steps[source,end,tuple(sorted([item,alternate]))]
            if old["paired"][name]["both"]!=paired[name]["E22"]:
                raise ValueError("Pair mismatch")
        if case["group"]=="journey":
            matches=[v for (k,t,ids),v in steps.items() if k==source and start<t<=end and item in ids]
            counts={arm:[sum(v[arm]==q for v in matches) for q in (1,0,-1)] for arm in ARMS}
            if counts["E22"]!=[old["journeys"][name]["both"][field] for field in ("supported","pending","reversed")]:
                raise ValueError("Path mismatch")
            journeys[name]=counts
    if set(journeys)!=set(links) or set(paired)!=set(old["paired"]):
        raise ValueError("Different ledger")
    unsupported={arm:sorted(k for k,counts in journeys.items() if any(counts[arm][1:])) for arm in ARMS}
    baseline=set(unsupported["E22"])
    if baseline!=set(old["impacts"]["both"]["unresolved"]):
        raise ValueError("Unmatched paths")
    totals={}
    for arm in ARMS:
        left=set(unsupported[arm])
        totals[arm]=dict(remaining=len(links)-len(left),unresolved=sorted(left),gained=sorted(baseline-left),
              lost=sorted(left-baseline),unchallenged=sum(sum(v[arm])==0 for v in journeys.values()),
              paired_support=sum(row[arm]==1 for row in paired.values()),
              paired_conflict=sum(row[arm]==-1 for row in paired.values()),
              all_steps=[sum(v[arm]==q for v in steps.values()) for q in (1,0,-1)])
    return dict(totals=totals,paired=paired,journeys=journeys,observed=dict(reasons),
                earlier_misses=old["impacts"]["both"]["original_misses"],score=digest(Path(__file__)),
                evidence=digest(OUT/"predictions.json"),commercial_release=False,placement=None,staff=None)


if __name__=="__main__":
    results=evidence()
    path=r.HERE/"scores.json"
    if sys.argv[1:]==["--verify"]:
        if load(path)!=results:
            raise ValueError("Changed scores")
    elif not sys.argv[1:]:
        write(path,results)
    else:
        raise ValueError("Unsupported arguments")
    for label,values in results["totals"].items():
        print(label,values)
    print(results["observed"])
