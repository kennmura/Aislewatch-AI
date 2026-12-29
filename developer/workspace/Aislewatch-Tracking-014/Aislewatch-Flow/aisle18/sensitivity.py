"""Descriptive uncertainty. No threshold, candidate or permission changes."""
import sys,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from aisle16.follow import iou
from aisle16.history import as_size,normalize
from aisle17.link_eval import overlap
from . import vote
from .measure import read,reviews,reading,ROOT,LABELS,CASES,STUDY,midpoints,write,load


def assess(truth,tracks,boxes,threshold,nearest):
    costs = np.zeros((len(truth),len(tracks)+len(truth)))
    for i,r in enumerate(truth):
        query = [(int(r["source_frame"]),normalize(r,"source")),
                 *((key[1],boxes[key]) for key in midpoints(r)),
                 (int(r["carry_frame"]),normalize(r,"carry"))]
        for j,tr in enumerate(tracks):
            if not float(r["window_start_s"])<=tr["proposal"]<float(r["window_end_s"]):
                continue
            _,dispute,gap = overlap(tr,r)
            if dispute or gap:
                continue
            hits = []
            for frame,box in query:
                t = frame/float(r["fps"])
                pts = [p for p in tr["points"] if p[1] is not None and abs(t-p[0])<=.10000001]
                if nearest and pts:
                    pts = [min(pts,key=lambda p:(abs(t-p[0]),p[0]))]
                hits.append(max((iou(as_size(p[1:5]),as_size(box)) for p in pts if box),default=0.))
            if min(hits)>=threshold:
                costs[i,j] = len(truth)+1+min(hits)
    assignment = zip(*linear_sum_assignment(-costs))
    return [truth[i]["case"] for i,j in assignment if costs[i,j]>0]


def compute():
    labels = {k:read(ROOT/(k+"-items.csv")) for k in CASES}
    consensus,_ = reviews(sum(labels.values(),[]))
    boxes = {"both":consensus}
    for s in ("A","B"):
        rows = reading(read(LABELS/(s+".csv")),set(consensus))
        boxes[s] = {k:b for k,(_,b) in rows.items()}
    hits = defaultdict(list)
    for name in CASES:
        tracks, = [tr for tag,tr,_ in vote.variants(STUDY/"vote",name) if tag=="confidence2"]
        for style,cutoff,near in [("both",.3,False),("both",.3,True),("A",.3,False),
                                  ("B",.3,False),("both",.35,False)]:
            key = f"{style}-IoU{cutoff}-"+("nearest" if near else "window")
            hits[key].extend(assess(labels[name],tracks,boxes[style],cutoff,near))
    return dict(research_only=True,commercial_release=False,denominator=23,
                note="Stricter threshold is a sensitivity check only. Primary IoU is 0.30.",
                hits=hits,totals={k:len(v) for k,v in hits.items()})


if __name__=="__main__":
    data = compute()
    if len(sys.argv)==2:
        write(Path(sys.argv[1]),data)
    print(data["totals"])
