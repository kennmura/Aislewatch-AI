"""Replay generated episodes. No operating thresholds or footage."""
from collections import Counter
from json import dumps
from aisle20 import placement
from . import review
from .fixtures import SOURCE,cases


def report():
    rows=[]
    for c in cases():
        base=placement.inspect(*c.e.inputs(),source_sha256=SOURCE)
        primary=base["flows"]["a"]
        result=review(*c.inputs(),source_sha256=SOURCE)
        def proposal(state,reopened):
            return "reopened" if reopened else "pending" if state=="open" else state
        rows.append(dict(name=c.name,physical=c.physical,expected=c.expected,
                         primary=proposal(primary["state"],"a" in base["removals"]),
                         mobile=proposal(result["state"],result["reopened"]),reason=result["reason"],
                         events=result["events"]))
    totals={}
    for algorithm in ("primary","mobile"):
        totals[algorithm]={k:dict(Counter(r[algorithm] for r in rows if r["physical"]==k))
                           for k in ("return","withdrawal","unconfirmed")}
    return dict(generated_only=True,release="NO-GO",totals=totals,controls=rows,
                unexpected=[r["name"] for r in rows if r["mobile"]!=r["expected"]])


if __name__=="__main__":
    print(dumps(report(),indent=2,allow_nan=False))
