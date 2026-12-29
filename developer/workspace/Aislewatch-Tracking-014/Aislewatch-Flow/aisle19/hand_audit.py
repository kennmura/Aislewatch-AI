"""Check recorded H19 outputs. No implicit labels for invisible hands."""
from collections import Counter
from pathlib import Path
import sys
from aisle16.follow import iou
from aisle16.history import as_size,normalize
from aisle18 import measure as m
from aisle18.replay import load,write,digest,CASES,ROOT
from . import joint,hands,combine


def audit(pred,raw):
    if load(pred/"freeze.json")!=hands.stamp(raw):
        raise ValueError("Stale estimator")
    table = m.compute(lambda k:[row for row in combine.routes(raw,k) if row[0]=="joint"])
    summaries = {}
    carry,trace = [],[]
    for key in CASES:
        data = m.verified(pred,key)
        tracks, = [rows for name,rows,_ in combine.routes(raw,key) if name=="joint"]
        by_id = {t["item_id"]:t for t in tracks}
        points = {(tr["item_id"],round(p[0]*10)):(p[1:5],p[0] in tr["disputes"])
                  for tr in tracks for p in tr["points"] if p[1] is not None and round(p[0]*10)%2==0}
        index = {}
        for item,t,wide,local,state in data["evidence"]:
            id_ = item,t
            if id_ in index or id_ not in points:
                raise ValueError("Extra hand observation")
            for v in (wide,local):
                if v not in {"overlap","unknown","other_position"}:
                    raise ValueError("Unexpected visibility assertion")
            if state!=hands.decision(wide,local,points[id_][1]):
                raise ValueError("Altered state")
            index[id_] = state
        if set(index)!=set(points) or data["contact"] is not None or data["placement"] is not None:
            raise ValueError("Missing observations or inferred contact")
        stats = [dict(Counter(row[i] for row in data["evidence"])) for i in (2,3,4)]
        if stats!=data["counts"]:
            raise ValueError("Counts differ")
        summaries[key] = dict(full=stats[0],local=stats[1],combined=stats[2],
                              full_calls=data["full_calls"],track_points=len(index))
        labels = m.read(ROOT/(key+"-items.csv"))
        links = {r["case"]:r["candidate"] for r in table["links"] if r["five_point"] and r["file"]==key+".mp4"}

        def observed(item,t,box):
            # Never search for a better hand view. Use the closest tracked timestamp only.
            options = [(abs(t-n/10),n) for k,n in index if k==item and abs(t-n/10)<=.1000001]
            if not options:
                return "missing"
            _,n = min(options)
            if points[item,n][1]:
                return "disputed"
            if iou(as_size(points[item,n][0]),as_size(box))<.30:
                return "off_item"
            return index[item,n]

        for label in labels:
            case = label["case"]
            tr = by_id.get(links.get(case))
            if tr and not float(label["window_start_s"])<=tr["proposal"]<float(label["window_end_s"]):
                raise ValueError("Wrong pickup association")
            t = int(label["carry_frame"])/float(label["fps"])
            state = observed(links[case],t,normalize(label,"carry")) if tr else "unlinked"
            carry.append(dict(case=case,state=state))
            if label["visibility"]=="visible_return":
                fixed = [r for r in m.read(ROOT/(key+"-trace.csv")) if r["case"]==case]
                for tr in tracks:
                    if not float(label["window_start_s"])<=tr["proposal"]<float(label["window_end_s"]):
                        continue
                    states = []
                    for p in fixed:
                        box = [float(p[c]) for c in ("x1","y1","x2","y2")]
                        states.append(observed(tr["item_id"],int(p["frame"])/30,box))
                    trace.append(dict(case=case,track=tr["item_id"],n=len(states),counts=dict(Counter(states)),
                                      destination=states[-1],eligible_for_automatic_closure=False))
    if len(carry)!=23:
        raise ValueError("Missing carry references")
    return dict(scope="visibility support only",status="NO-GO",independent=False,contact=None,
                placement=None,summary=summaries,carry=carry,trace=trace,
                frozen=digest(pred/"predictions.json"),code=digest(Path(__file__)),
                carry_counts=dict(Counter(c["state"] for c in carry)))


if __name__=="__main__":
    result = audit(*map(Path,sys.argv[1:3]))
    write(Path(sys.argv[3]),result)
    print(result["summary"],result["carry_counts"],result["trace"])
