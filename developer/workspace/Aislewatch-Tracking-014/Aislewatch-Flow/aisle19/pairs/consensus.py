"""Experimental symmetric whole-path selection for a pair of proposals."""
from itertools import product
from pathlib import Path
import sys
from aisle18 import measure as m
from aisle18.replay import write,load,digest
from aisle18.verify import check,alignment
from aisle16.history import as_size
from aisle16.follow import iou
from aisle19.boundary import exclusive
from .isolate import HERE,BASE,additions


def samples(row,t):
    start = round(10*t)
    lookup = {round(p[0]*10):as_size(p[1:5]) for p in row["points"] if p[1] is not None}
    return [lookup.get(n) for n in range(start,start+15)]


def support(rows):
    boxes = [samples(r,r["proposal"]) for r in rows]
    return [sum(iou(a,b) if a and b else 0 for j,other in enumerate(boxes)
                if j!=i for a,b in zip(seq,other))/(15*(len(rows)-1))
            for i,seq in enumerate(boxes)]


def select(a,b):
    if len(a)!=4 or len(b)!=4:
        return []
    t = max(a[0]["proposal"],b[0]["proposal"])
    choices = []
    for (x,s),(y,u) in product(zip(a,support(a)),zip(b,support(b))):
        risk = max(iou(i,j) if i and j else 1 for i,j in zip(samples(x,t),samples(y,t)))
        choices.append(((s+u)/2-risk,[x,y]))
    choices.sort(key=lambda r:-r[0])
    return choices[0][1] if choices[0][0]>choices[1][0]+1e-12 else []


def propose(folder,key):
    pairs = m.verified(folder,key)["pairs"]
    indices = {i:[] for p in pairs for i in p}
    times = []
    for tag,rows,times in additions(folder,key):
        for r in rows:
            indices[int(r["item_id"].split("-")[-1])].append(r)
    return [r for i,j in pairs for r in select(indices[i],indices[j])],times


def assess(folder):
    predictions = {}
    info = {}
    for key in m.CASES:
        base = m.verified(BASE,key)["tracks"]
        extra,times = propose(folder,key)
        rows,cuts = exclusive(base+extra)
        info[key] = dict(ids=[r["item_id"] for r in extra],cuts=cuts,
                disputes={r["item_id"]:r["disputes"] for r in rows if r["disputes"]})
        predictions[key] = [("B19",exclusive(base)[0],[r["proposal"] for r in base]),
                            ("consensus",rows,[r["proposal"] for r in base]+times)]
    data = m.compute(lambda k:predictions[k])
    trace = m.read(m.ROOT/"merl1-trace.csv")
    linked = [r for r in data["links"] if r["variant"]=="consensus" and
              r["five_point"] and r["candidate"] in info["merl1"]["ids"]]
    detail = {}
    for row in linked:
        tr, = [t for t in predictions["merl1"][1][1] if t["item_id"]==row["candidate"]]
        marks = [r for r in trace if r["case"]==row["case"]]
        audit = []
        for item in marks:
            b = as_size([float(item[k]) for k in ("x1","y1","x2","y2")])
            t = float(item["frame"])/30
            pts = [p for p in tr["points"] if p[1] is not None and
                   abs(p[0]-t)<=.10000001 and p[0] not in tr["disputes"]]
            best = max((iou(as_size(p[1:5]),b) for p in pts),default=0.)
            audit.append(dict(frame=item["frame"],phase=item["phase"],iou=best))
        detail[row["case"]] = audit
    summary = dict(research_only=True,status="NO-GO",disputes=info,trace=detail,
        code=digest(Path(__file__)),plan=digest(HERE/"CONSENSUS-PLAN.md"),
        predictions=digest(folder/"predictions.json"))
    return data,summary,[(k+".mp4",r[1][1]) for k,r in predictions.items()]


def main(mode,folder,result):
    data,report,tracks = assess(folder)
    if mode=="score":
        m.output(result,data)
    elif mode!="verify":
        raise ValueError("Unknown command")
    report["aligned"] = alignment(result,"consensus",tracks)
    if mode=="score":
        write(result/"details.json",report)
    check(result,data)
    if load(result/"details.json")!=report:
        raise ValueError("Consensus differs")
    print(report["disputes"]["merl1"]["ids"],len(report["aligned"]),report["aligned"])
    print("NO-GO. Research only.")


if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:]))
