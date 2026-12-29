"""Audit Q19 hand evidence. Deliberately no rule for approving a destination."""
from pathlib import Path
from collections import Counter
import sys
from aisle16.history import as_size,normalize
from aisle16.follow import iou
from aisle18 import measure as m
from aisle18.replay import CASES,ROOT,load,write,digest
from . import hands,hand_follow


def audit(folder):
    if load(folder/"freeze.json")!=hand_follow.stamp():
        raise ValueError("Hand comparison changed")
    pool = {k:hand_follow.routes(k) for k in CASES}
    labels = m.compute(lambda k:[pool[k]])["links"]
    hits = {r["case"]:r["candidate"] for r in labels if r["five_point"]}
    if len(hits)!=19:
        raise ValueError("Unexpected prior")
    samples,returns = [],[]
    summary = {}
    for k in CASES:
        data = m.verified(folder,k)
        _,rows,_ = pool[k]
        frames = {(tr["item_id"],round(t*10)):([l,y,r,b],t in tr["disputes"])
                  for tr in rows for t,l,y,r,b,_ in tr["points"] if l is not None and round(t*10)%2==0}
        observed = {}
        for key,n,wide,local,state in data["evidence"]:
            if (key,n) in observed or (key,n) not in frames:
                raise ValueError("Unexpected evidence")
            if hands.decision(wide,local,frames[key,n][1])!=state:
                raise ValueError("Invalid visibility")
            observed[key,n] = state
        if set(frames)!=set(observed) or data["contact"] is not None or data["placement"] is not None:
            raise ValueError("Incomplete or unsafe hand observations")
        summary[k] = dict(Counter(observed.values()))

        def classify(item,frame,box):
            if not item:
                return "unlinked"
            options = [(abs(n*3-frame),n) for key,n in frames if item==key and abs(n*3-frame)<=3]
            if not options:
                return "missing"
            _,n = min(options)
            b,dispute = frames[item,n]
            if dispute:
                return "disputed"
            if iou(as_size(b),as_size(box))<.30:
                return "off_item"
            return observed[item,n]

        for r in m.read(ROOT/(k+"-items.csv")):
            case = r["case"]
            key = hits.get(case)
            samples.append(dict(case=case,item=key,carry=classify(key,int(r["carry_frame"]),normalize(r,"carry"))))
            if r["visibility"]=="visible_return":
                marks = [p for p in m.read(ROOT/(k+"-trace.csv")) if p["case"]==case]
                states = [classify(key,int(a["frame"]),[float(a[z]) for z in ("x1","y1","x2","y2")])
                          for a in marks]
                returns.append(dict(case=case,item=key,n=len(states),observed=dict(Counter(states)),
                                    destination=states[-1],closure=False))
    return dict(code=digest(Path(__file__)),source=digest(folder/"predictions.json"),status="NO-GO",
                research_only=True,contact=None,placement=None,totals=summary,carry=samples,
                counts=dict(Counter(r["carry"] for r in samples)),returns=returns)


if __name__=="__main__":
    result = audit(Path(sys.argv[1]))
    write(Path(sys.argv[2]),result)
    print(result["totals"],result["counts"],result["returns"])
