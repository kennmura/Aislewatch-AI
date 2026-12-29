"""Recheck all 205 sampled positions on frozen Q19 track IDs. No model selection."""
from pathlib import Path
from unittest.mock import patch
import sys
from aisle18.replay import load,write,digest,CASES
from aisle18 import measure as m
from aisle19 import full,dense,hand_follow
from . import path


def audit():
    src=path.HERE/"pred"
    if load(src/"freeze.json")!=path.stamp():
        raise ValueError("Path receipt changed")
    native=load(dense.STUDY/"dense.json")
    if dense.evaluate(dense.STUDY)!=native:
        raise ValueError("Anchor observations changed")
    results={}
    fixed={r["case"]:r["fixed_id"] for r in native["points"]}
    for method in path.METHODS:
        def routes(k):
            d=m.verified(src,k)["arms"][method]
            return method,d["tracks"],m.verified(full.HERE/"native",k)["times"]
        with patch.object(hand_follow,"routes",routes):
            data=dense.evaluate(dense.STUDY)
        if {r["case"]:r["fixed_id"] for r in data["points"]}!=fixed:
            raise ValueError("Changed identity")
        compare={}
        for tag in ("iou","nearest"):
            regression=[]
            recovery=[]
            for a,b in zip(native["points"],data["points"],strict=True):
                if (a["case"],a["frame"])!=(b["case"],b["frame"]):
                    raise ValueError("Changed denominator")
                if a[tag]>=.30>b[tag]:
                    regression.append([a["case"],a["frame"]])
                if b[tag]>=.30>a[tag]:
                    recovery.append([a["case"],a["frame"]])
            compare[tag]=dict(lost=regression,gained=recovery)
        results[method]=dict(checks=data,delta=compare)
    return dict(results=results,reference=digest(dense.STUDY/"dense.json"),
                inputs=digest(src/"predictions.json"),code=digest(Path(__file__)),status="NO-GO")


if __name__=="__main__":
    report=audit()
    write(Path(sys.argv[1]),report)
    for k,v in report["results"].items():
        print(k,v["checks"]["totals"],v["delta"])
