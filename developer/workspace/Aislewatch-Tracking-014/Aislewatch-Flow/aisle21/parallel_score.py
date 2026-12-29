"""Reconcile T21 with both earlier implementations, including every tracking point."""
from pathlib import Path
import sys
from aisle18.replay import CASES,digest,write,load
from aisle18.measure import verified
from aisle20 import fast,fast_score
from . import parallel as p


def check(target):
    if load(target/"contract.json")!=p.stamp():
        raise ValueError("Worker contract changed")
    engine=target/"engine"
    receipts=load(target/"receipts.json")
    current=fast_score.compare(engine)
    prior=fast_score.compare(fast.HERE/"pred")
    if prior!=load(fast.HERE/"comparison.json"):
        raise ValueError("Reference changed")
    if receipts["engine"]!=digest(engine/"predictions.json") or len(receipts["timing"])!=len(CASES):
        raise ValueError("Changed engine receipt")
    data={}
    for n,(key,(end,_)) in enumerate(CASES.items()):
        timing=target/("timing"+str(n+1)+".json")
        if digest(timing)!=receipts["timing"][n]:
            raise ValueError("Timing changed")
        log=load(timing)
        prev=verified(fast.HERE/"pred"/"native",key)
        obs=verified(engine/"native",key)
        if not fast.same_payload(prev,obs) or log["source"]!=obs["source_sha256"]:
            raise ValueError("Final decisions differ")
        metrics=log["steps"]
        if not metrics or any(r["samples"]!=(end-.5)*10 or
                not 0<=r["enqueued_peak"]<=p.WORKERS or not 0<=r["tracked_pixel_bytes"]<=p.BUDGET
                or r["elapsed_s"]<=0 for r in metrics):
            raise ValueError("Unsupported batch")
        assert_equal=load(fast.HERE/"pred"/(key+"-strong.json"))
        new=load(engine/(key+"-strong.json"))
        if not fast.same_payload(assert_equal,new):
            raise ValueError("Initial selections differ")
        data[key]=dict(elapsed_s=obs["elapsed_s"],previous_s=prev["elapsed_s"],
                       source_s=end,peak_bytes=obs["peak_bytes"],old_peak_bytes=prev["peak_bytes"],
                       jobs=sum(r["tracks"] for r in metrics),steps=len(metrics),
                       max_active=max(r["enqueued_peak"] for r in metrics),
                       max_queue_pixels_bytes=max(r["tracked_pixel_bytes"] for r in metrics),
                       tracking_s=sum(r["elapsed_s"] for r in metrics),
                       output=digest(engine/"native"/(key+".json")))
    totals={k:sum(row[k] for row in data.values()) for k in ("elapsed_s","previous_s","source_s","jobs","tracking_s")}
    totals.update(observations=current["totals"]["observations"],tracks=current["totals"]["tracks"])
    return dict(records=data,totals=totals,scorer=digest(Path(__file__)),evidence=digest(target/"receipts.json"),
                local_retired_only=True,commercial_release=False)


if __name__=="__main__":
    source,dest=map(Path,sys.argv[1:])
    result=check(source)
    write(dest,result)
    print(result["totals"])
