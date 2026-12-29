"""Score all approved historical observations. Never used to train, calibrate or certify."""
from collections import defaultdict
from pathlib import Path
import sys
from aisle18 import measure as m, sensitivity
from aisle18.replay import digest,write,load
from aisle16.history import as_size
from aisle16.follow import iou
from . import refine, boundary


def trace_coverage(rows,items,trace):
    """Dense samples for the two previously visible returns. Best one fixed ID per item.
    Counts are an optimistic spatial upper bound, never evidence of hand separation.
    """
    result = {}
    for r in items:
        if r["visibility"]!="visible_return":
            continue
        marks = [a for a in trace if a["case"]==r["case"]]
        if not marks or marks[0]["phase"]!="source" or marks[-1]["phase"]!="destination":
            raise ValueError("Missing trace")
        reports = {}
        for tr in rows:
            if not float(r["window_start_s"])<=tr["proposal"]<float(r["window_end_s"]):
                continue
            overlaps = []
            for a in marks:
                truth = as_size([float(a[k]) for k in ("x1","y1","x2","y2")])
                t = float(a["frame"])/float(r["fps"])
                points = [p for p in tr["points"] if abs(p[0]-t)<=.10000001 and p[1] is not None
                          and p[0] not in tr["disputes"]]
                overlaps.append(max((iou(as_size(p[1:5]),truth) for p in points),default=0.))
            reports[tr["item_id"]] = dict(total=len(overlaps),matches=sum(x>=.30 for x in overlaps),
                                source=overlaps[0],destination=overlaps[-1],overlaps=overlaps)
        result[r["case"]] = reports
    return result


def assess(folder,fit):
    groups = {}
    diagnostics = defaultdict(dict)
    labels = {k:m.read(m.ROOT/(k+"-items.csv")) for k in m.CASES}
    known,_ = m.reviews(sum(labels.values(),[]))
    readings = {"both":known}
    for n in ("A","B"):
        vals = m.reading(m.read(m.LABELS/(n+".csv")),set(known))
        readings[n] = {k:v for k,(_,v) in vals.items()}
    conditions = [("primary","both",.30,False),("nearest","both",.30,True),
                  ("A","A",.30,False),("B","B",.30,False),("stricter","both",.35,False)]
    for k in m.CASES:
        groups[k] = list(refine.variants(folder,k,fit))
        for tag,rows,_ in groups[k]:
            hits = {label:sensitivity.assess(labels[k],rows,readings[reader],cut,near)
                    for label,reader,cut,near in conditions}
            diagnostics[tag][k] = dict(hits=hits)
            if k=="merl1":
                trace = m.read(m.ROOT/"merl1-trace.csv")
                diagnostics[tag][k]["dense"] = trace_coverage(rows,labels[k],trace)
            if tag in ("S19","V18"):
                diagnostics[tag][k]["cuts_if_exclusive"] = boundary.exclusive(rows)[1]
    totals = {}
    for tag,scenes in diagnostics.items():
        totals[tag] = {key:sum(len(r["hits"][key]) for r in scenes.values())
                       for key,*_ in conditions}
    scores = m.compute(lambda k:groups[k])
    for row in scores["metrics"]:
        if row["subset"]=="pooled" and tuple(row[k] for k in ("tp","fn","fp","tn"))!=(19,3,0,27):
            raise ValueError("Changed pickup set")
    if totals["V18"]["primary"]!=13:
        raise ValueError("Historical link discrepancy")
    return scores,dict(research_only=True,status="NO-GO",denominator=23,
                same_window=totals,details=diagnostics,code=digest(Path(__file__)),
                inputs=digest(folder/"predictions.json"),independent_test=False,placement=None,staff=None)


def report(folder,fit,out):
    scores,data = assess(folder,fit)
    m.output(out,scores)
    write(out/"sensitivity.json",data)
    for tag,t in data["same_window"].items():
        print(tag,t)
        for case,paths in data["details"][tag]["merl1"]["dense"].items():
            print(case,[(k,d["matches"],d["total"],round(d["destination"],2)) for k,d in paths.items()])


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
