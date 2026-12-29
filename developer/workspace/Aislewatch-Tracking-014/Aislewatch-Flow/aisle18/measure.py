"""Offline retrospective scorecard, no eligible qualification output."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from aisle16.follow import iou
from aisle16.history import as_size
from aisle17.temporal import operating_metrics
from aisle17.temporal_eval import BASE
from aisle17.link_eval import assign,overlap
from .replay import (ROOT,STUDY,PREV,CASES,SOURCE,load,write,digest,
                     collisions,freeze)
from . import nano,seed

LABELS = STUDY/"labels"
SERIES = ["hz10","hz30","n1hz10","n1hz30","n2hz10","n2hz30","learned"]


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(p,rows):
    with p.open("x",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def midpoints(row):
    a,b = int(row["source_frame"]),int(row["carry_frame"])
    return [(row["case"],round(a+(b-a)*k/4)) for k in (1,2,3)]


def reading(rows,expected):
    boxes = {}
    for r in rows:
        key = r["case"],int(r["frame"])
        if key in boxes or key not in expected:
            raise ValueError("Extra or duplicate reading")
        v = r["visibility"]
        if v not in {"clear","partial","hidden","uncertain"}:
            raise ValueError("Unknown visibility")
        fields = [r[k] for k in ("x1","y1","x2","y2")]
        if v in {"hidden","uncertain"}:
            if any(fields):
                raise ValueError("Inferred invisible coordinates")
            boxes[key] = (v,None)
        else:
            x,y,u,w = b = tuple(map(float,fields))
            if not (0<=x<u<=1 and 0<=y<w<=1):
                raise ValueError("Invalid normalized box")
            boxes[key] = v,b
    if set(boxes)!=expected:
        raise ValueError("Missing readings")
    return boxes


def consensus(a,b,third=None):
    def compare(c,d):
        return iou(as_size(c[1]),as_size(d[1])) if c[1] and d[1] else 0.
    def agree(c,d):
        return compare(c,d)>=.5 or (c[1] is d[1] is None and c[0]==d[0])
    conflict = not agree(a,b)
    if conflict:
        if third is None:
            raise ValueError("Adjudication missing")
        if not (agree(a,third) or agree(b,third)):
            return "uncertain",None,compare(a,b),True
        j,k = max([r for r in [a,b] if agree(r,third)],key=lambda r:compare(r,third)),third
    else:
        j,k = a,b
    if j[1] is None:
        return j[0],None,compare(a,b),conflict
    return ("clear" if j[0]==k[0]=="clear" else "partial",
            tuple((x+y)/2 for x,y in zip(j[1],k[1])),compare(a,b),conflict)


def reviews(labels):
    expected = {k for row in labels for k in midpoints(row)}
    if len(expected)!=69 or len(labels)!=23:
        raise ValueError("Missing item reference")
    a,b = [reading(read(LABELS/(n+".csv")),expected) for n in ("A","B")]
    c = reading(read(LABELS/"C.csv"),expected) if (LABELS/"C.csv").exists() else {}
    ready,details = {},[]
    for k in sorted(expected):
        v,box,q,conflict = consensus(a[k],b[k],c.get(k))
        ready[k] = box
        details.append(dict(case=k[0],frame=k[1],visibility_a=a[k][0],visibility_b=b[k][0],
                            mutual_iou=q,adjudication=conflict,visibility=v,
                            **dict(zip(["x1","y1","x2","y2"],box or [""]*4))))
    return ready,details


def quality(tr,row,known):
    (first,last),conflict,gap = overlap(tr,row)
    mid = []
    for key in midpoints(row):
        truth = known[key]
        t = key[1]/float(row["fps"])
        mid.append(max((iou(as_size(p[1:5]),as_size(truth)) for p in tr["points"]
                      if truth and p[1] is not None and abs(p[0]-t)<=.10000001),default=0.))
    return [first,*mid,last],bool(conflict),bool(gap)


def match(labels,tracks,known):
    if len(set(t["item_id"] for t in tracks))!=len(tracks):
        raise ValueError("Duplicate prediction ID")
    endpoints = assign(labels,tracks)
    cost = np.zeros((len(labels),len(tracks)+len(labels)))
    values = {}
    for i,row in enumerate(labels):
        for j,tr in enumerate(tracks):
            points,conflict,gap = values[i,j] = quality(tr,row,known)
            if min(points)>=.30 and not conflict and not gap:
                cost[i,j] = len(labels)+1+min(points)
    mapping = dict(zip(*linear_sum_assignment(-cost)))
    report = []
    for i,(row,ep) in enumerate(zip(labels,endpoints)):
        j = mapping[i]
        linked = bool(cost[i,j]>0)
        if not linked and tracks:
            j = max(range(len(tracks)),key=lambda n:(
                tracks[n]["item_id"]==ep["track"],sum(q>=.3 for q in values[i,n][0]),
                sum(values[i,n][0])))
        points,conflict,gap = values[i,j] if tracks else ([0.]*5,False,False)
        visible = all(known[k] is not None for k in midpoints(row))
        tr = tracks[j] if tracks else None
        reason = ("confirmed at all five" if linked else "insufficient visibility" if not visible
                  else "no prediction" if not tracks else "missing pickup" if points[0]<.30
                  else "missing carry" if points[-1]<.30 else "missed intermediate" if min(points)<.30
                  else "conflicting tracks" if conflict else "broken path" if gap else "duplicate")
        report.append(dict(case=row["case"],file=row["file"],endpoint_match=ep["linked"],
                         endpoint_id=ep["track"],five_point=int(linked),visible=int(visible),
                         candidate=tr["item_id"] if tr else "",reason=reason,dispute=int(conflict),
                         gap=int(gap),source=points[0],quarter=points[1],half=points[2],
                         three_quarters=points[3],carry=points[4],
                         any_source=int(any(values[i,k][0][0]>=.3 for k in range(len(tracks)))),
                         any_carry=int(any(values[i,k][0][-1]>=.3 for k in range(len(tracks))))))
    return report


def verified(folder,key):
    p = folder/(key+".json")
    if digest(p)!=load(folder/"predictions.json")[key]:
        raise ValueError("Prediction hash mismatch")
    data = load(p)
    if data["source_sha256"]!=load(ROOT/(key+".mp4.json"))["sha256"]:
        raise ValueError("Unmatched recording")
    return data


def replay_sets(key):
    historical = load(BASE/(key+".json"))["tracks"]
    prev = verified(PREV,key)["tracks"]
    prop = verified(SOURCE,key)["proposals"]
    yield "original16",historical,[t["pickup"]["seconds"] for t in historical]
    yield "temporal17",prev,[p["seconds"] for p in prop if p["temporal"]]
    for model in SERIES:
        folder = STUDY/model
        data = verified(folder,key)
        expected = (seed.stamp(STUDY/"fit") if model=="learned" else freeze()
                    if model.startswith("hz") else nano.stamp(int(model[1]),data["rate"],STUDY/"hz10"))
        if expected!=load(folder/"freeze.json"):
            raise ValueError("Changed replay dependencies "+model)
        if data["samples"]!=(CASES[key][0]-.5)*data.get("rate",10):
            raise ValueError("Missing samples")
        variants = data["tracks"] if model=="learned" else {model:data["tracks"]}
        for tag,rows in variants.items():
            if len(rows)+len(data.get("no_seed",[]))!=len(prop):
                raise ValueError("Proposal loss")
            temporal = [r for r in rows if r["temporal"]]
            if model=="hz10" and [r["points"] for r in temporal]!=[r["points"] for r in prev]:
                raise ValueError("Prior tracker differs")
            yield tag+"_forest",collisions(temporal),[p["seconds"] for p in prop if p["temporal"]]
            yield tag+"_motion",collisions(rows),[p["seconds"] for p in prop]
            if model=="learned":
                accepted = [r for r in rows if r["accepted"]]
                yield tag+"_cutoff",collisions(accepted),[r["proposal"] for r in accepted]


def summarize(items,windows):
    keys = {r["case"] for r in items}
    if len(keys)!=len(items) or len({r["case"] for r in windows})!=len(windows):
        raise ValueError("Duplicated truth")
    valid = [r for r in windows if r["label"] in ("yes","no")]
    result = operating_metrics([r["label"]=="yes" for r in valid],[r["proposals"]>0 for r in valid])
    result.update(n=len(items),unclear=len(windows)-len(valid),
                  endpoints=sum(r["endpoint_match"] for r in items),
                  five=sum(r["five_point"] for r in items),
                  source=sum(r["any_source"] for r in items),
                  carry=sum(r["any_carry"] for r in items))
    return result


def compute(iterator=replay_sets):
    truth = {key:read(ROOT/(key+"-items.csv")) for key in CASES}
    known,details = reviews(sum(truth.values(),[]))
    items,windows = [],[]
    for key,(end,suffix) in CASES.items():
        timeline = read(ROOT/(key+suffix))
        if len(timeline)*5!=end:
            raise ValueError("Missing windows")
        for tag,tracks,times in iterator(key):
            for i,r in enumerate(timeline):
                if (float(r["start"]),float(r["end"]))!=(5*i,5*(i+1)):
                    raise ValueError("Timeline changed")
                windows.append(dict(variant=tag,case=r["case"],file=r["file"],label=r["label"],
                               start=r["start"],end=r["end"],
                               proposals=sum(i*5<=t<(i+1)*5 for t in times)))
            items.extend(dict(variant=tag,**entry) for entry in match(truth[key],tracks,known))
    reports = []
    for tag in dict.fromkeys(w["variant"] for w in windows):
        for subset in [*CASES,"pooled"]:
            keep = lambda r:r["variant"]==tag and (subset=="pooled" or r["file"]==subset+".mp4")
            i,w = list(filter(keep,items)),list(filter(keep,windows))
            row = summarize(i,w)
            if subset=="pooled" and (len(i),len(w),row["unclear"])!=(23,51,2):
                raise ValueError("Wrong denominator")
            reports.append(dict(variant=tag,subset=subset,**row))
    return {"links":items,"windows":windows,"review":details,"metrics":reports}


def output(folder,results):
    folder.mkdir(parents=True,exist_ok=False)
    for key,rows in results.items():
        save(folder/(key+".csv"),rows)
    for r in results["metrics"]:
        if r["subset"]=="pooled":
            print(r["variant"],*(r[k] for k in ("tp","fn","fp","tn","source","carry","endpoints","five")))
    write(folder/"report.json",dict(status="NO-GO",placement=None,staff=None,independent_test=False,
        sha256={p.name:digest(p) for p in sorted(folder.glob("*.csv"))},
        readings={p.name:digest(p) for p in sorted(LABELS.glob("*.csv"))},
        scorer=digest(Path(__file__))))


if __name__=="__main__":
    output(Path(sys.argv[1]),compute())
