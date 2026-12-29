"""Prediction-blind additional observations. Never assign a different trajectory."""
from pathlib import Path
from collections import Counter
import sys
from aisle18.replay import CASES,RUNS,ROOT,load,write,digest
from aisle18 import measure as m
from aisle16.history import as_size,normalize
from aisle16.follow import iou
from . import hand_follow,support
from .boundary import exclusive

STUDY = RUNS/"dense19"


def additional(row):
    s,e = int(row["source_frame"]),int(row["carry_frame"])
    base = [round(s+(e-s)*k/4) for k in range(5)]
    if len(set(base))!=5 or e<=s:
        raise ValueError("Expected distinct chronological references")
    return [(row["case"],round((a+b)/2)) for a,b in zip(base,base[1:]) if b-a>=2]


def extra_readings(labels,folder):
    expected = {z for row in labels for z in additional(row)}
    if len(expected)!=90:
        raise ValueError("Incorrect additional denominator")
    a,b = [m.reading(m.read(folder/(k+".csv")),expected) for k in ("A","B")]
    def disagree(k):
        x,y = a[k],b[k]
        if x[1] is None or y[1] is None:
            return x[0]!=y[0]
        return iou(as_size(x[1]),as_size(y[1]))<.5
    disputes = {k for k in expected if disagree(k)}
    return expected,a,b,disputes


def obs_at(track,n,box,nearest):
    if not box:
        return 0.
    t=n/30
    options = [p for p in track["points"] if p[1] is not None and abs(p[0]-t)<=.10000001]
    if not options:
        return 0.
    if nearest:
        options = [min(options,key=lambda p:(abs(p[0]-t),p[0]))]
    return max((iou(as_size(p[1:5]),as_size(box)) for p in options if p[0] not in track["disputes"]),default=0.)


def evaluate(folder):
    labels = {k:m.read(ROOT/(k+"-items.csv")) for k in CASES}
    all_rows = sum(labels.values(),[])
    known,_ = m.reviews(all_rows)
    expected,a,b,conflicts = extra_readings(all_rows,folder)
    c = m.reading(m.read(folder/"C.csv"),conflicts) if conflicts else {}
    pair = {}
    by_frame = {}
    for row in all_rows:
        for case,n in additional(row):
            status,rect,q,dispute = m.consensus(a[case,n],b[case,n],c.get((case,n)))
            pair[case,n] = dict(visibility=status,box=rect,iou=q,disputed=dispute)
            if rect:
                by_frame.setdefault((row["file"],n),{})[case] = rect
    if set(pair)!=expected:
        raise ValueError("Dropped reference")
    assignments = m.read(support.STUDY/"scores"/"links.csv")
    assignment = {r["case"]:r["candidate"] for r in assignments
                  if r["variant"]=="path_vote" and r["five_point"]=="1"}
    if len(assignment)!=19 or set(assignment)!=set(load(support.STUDY/"scores"/"sensitivity.json")
                                                ["cases"]["path_vote"]["primary"]):
        raise ValueError("Frozen assignments changed")
    output,all_checks = [],[]
    for k in CASES:
        _,tracks,_ = hand_follow.routes(k)
        lookup = {tr["item_id"]:tr for tr in tracks}
        for row in labels[k]:
            case = row["case"]
            tr = lookup.get(assignment.get(case))
            extra = additional(row)
            old = {int(row[p+"_frame"]):normalize(row,p) for p in ("source","carry")}
            old.update({n:known[case,n] for _,n in m.midpoints(row)})
            new = {n:pair[case,n]["box"] for _,n in extra}
            if set(new).intersection(old):
                raise ValueError("Repeated checkpoint")
            checked = []
            for n,box in sorted({**old,**new}.items()):
                hit = obs_at(tr,n,box,False) if tr else 0.
                nearest = obs_at(tr,n,box,True) if tr else 0.
                rivals = by_frame.get((row["file"],n),{})
                competing = {other:obs_at(tr,n,rect,True) for other,rect in rivals.items()
                             if other!=case and tr and n in new}
                stronger = [other for other,v in competing.items() if v>=.30 and v>nearest]
                test = dict(case=case,frame=n,additional=n in new,fixed_id=assignment.get(case),
                           visible=box is not None,iou=hit,nearest=nearest,stronger_rivals=stronger,
                           other_boxes=len(competing))
                all_checks.append(test)
                checked.append(test)
            output.append(dict(case=case,original=bool(tr),checks=len(checked),
                          dense=all(r["iou"]>=.30 for r in checked),
                          nearest=all(r["nearest"]>=.30 for r in checked),
                          extra_hits=sum(r["additional"] and r["iou"]>=.30 for r in checked),
                          missing=[r["frame"] for r in checked if r["iou"]<.30]))
    totals = {field:sum(row[field] for row in output)
              for field in ("original","dense","nearest","extra_hits","checks")}
    if len(output)!=23 or totals["checks"]!=205:
        raise ValueError("Dense denominator changed")
    totals.update(additional=len(pair),disputes=len(conflicts),rivals=sum(r["other_boxes"] for r in all_checks),
                  possible_swaps=sum(bool(r["stronger_rivals"]) for r in all_checks),
                  visibility=dict(Counter(row["visibility"] for row in pair.values())))
    return dict(research_only=True,status="NO-GO",qualification=False,denominator=23,placement=None,
                totals=totals,items=output,points=all_checks,code=digest(Path(__file__)),
                readings={k:digest(folder/(k+".csv")) for k in (["A","B","C"] if conflicts else ["A","B"])},
                plan=digest(folder/"PLAN.md"),predictions=digest(support.STUDY/"pred"/"predictions.json"))


if __name__=="__main__":
    if sys.argv[1:]==["conflicts"]:
        truth = sum([m.read(ROOT/(k+"-items.csv")) for k in CASES],[])
        print(sorted(extra_readings(truth,STUDY)[3]))
    elif sys.argv[1:]==["check"]:
        result = evaluate(STUDY)
        if load(STUDY/"dense.json")!=result:
            raise ValueError("Changed dense diagnostic")
        print(result["totals"])
    elif sys.argv[1:]==["score"]:
        result = evaluate(STUDY)
        write(STUDY/"dense.json",result)
        print(result["totals"])
    else:
        raise ValueError("Expected conflicts, score or check")
