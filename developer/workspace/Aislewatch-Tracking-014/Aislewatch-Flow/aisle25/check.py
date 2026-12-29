"""Compare complete results to the previous implementation without re-running video."""
import math
import sys
from pathlib import Path
from aisle24 import score as ref
from aisle18.replay import CASES,load,digest,write
from aisle18.measure import verified
from aisle20 import fast,fast_score
from . import queue as q

OUT=q.HERE/"pred"
SCORE=q.HERE/"score.json"


def steps(log,end,old):
    if not log or len(old)!=len(log):
        raise ValueError("Missing pass")
    for item,base in zip(log,old,strict=True):
        if not all(type(item[k]) is int and item[k]>=0 for k in ("tracks","samples","segments",
            "peak_frames","job_peak","tracked_pixel_bytes","peak_bytes","waits")):
            raise ValueError("Invalid count")
        if not all(type(item[k]) in (int,float) and math.isfinite(item[k]) for k in (
                    "elapsed_s","max_wait_s","blocked_s")):
            raise ValueError("Invalid time")
        tracks=item["tracks"]
        n=item["segments"]
        high=item["peak_frames"]
        if (item["samples"]!=(end-.5)*10 or tracks!=base["tracks"] or item["samples"]!=base["samples"] or
            item["waits"]>n or not 2*tracks<=n<=6*tracks or
            not 0<=item["job_peak"]<=min(n,q.p.WORKERS) or
            not 0<=item["max_wait_s"]<=item["blocked_s"]<=item["elapsed_s"] or item["elapsed_s"]<=0 or
            item["tracked_pixel_bytes"]!=high*920*680*3 or
            item["tracked_pixel_bytes"]>min(q.LIMIT,item["peak_bytes"]) or item["peak_bytes"]<=0 or
            (tracks and min(high,item["job_peak"])==0)):
            raise ValueError("Unreconciled queue")


def compare():
    prior=ref.compare()
    if prior!=load(ref.w.HERE/"score.json") or load(OUT/"contract.json")!=q.stamp():
        raise ValueError("Unmatched contract")
    r=load(OUT/"receipts.json")
    if (r["engine"]!=digest(OUT/"engine/predictions.json") or len(r["timing"])!=len(CASES)):
        raise ValueError("Invalid receipt")
    counts=fast_score.compare(OUT/"engine")["totals"]
    if (counts["observations"],counts["tracks"])!=(3080,23):
        raise ValueError("Unexpected outcome")
    results={}
    for n,(key,(end,_)) in enumerate(CASES.items()):
        old=ref.OUT
        data=verified(OUT/"engine/native",key)
        before=verified(old/"engine/native",key)
        strong=key+"-strong.json"
        new=load(OUT/"engine"/strong)
        if not fast.same_payload(data,before) or not fast.same_payload(new,load(old/"engine"/strong)):
            raise ValueError("Prediction or localization changed")
        name=f"timing{n+1}.json"
        if digest(OUT/name)!=r["timing"][n]:
            raise ValueError("Changed time report")
        timing=load(OUT/name)
        log=timing["steps"]
        if timing["source"]!=data["source_sha256"]:
            raise ValueError("Pass belongs to a different source")
        steps(log,end,load(old/name)["steps"])
        record=dict(source_s=end,seeds=sum(i["tracks"] for i in log),passes=len(log),
             frames=max(i["peak_frames"] for i in log),pixels=max(i["tracked_pixel_bytes"] for i in log),
             peak_bytes=data["peak_bytes"],elapsed_s=data["elapsed_s"],tracking_s=sum(i["elapsed_s"] for i in log),
             segments=sum(i["segments"] for i in log),waits=sum(i["waits"] for i in log),
             waits_s=sum(i["blocked_s"] for i in log),max_wait_s=max(i["max_wait_s"] for i in log))
        if (record["peak_bytes"]<max(i["peak_bytes"] for i in log) or
                not 0<record["tracking_s"]<=record["elapsed_s"]):
            raise ValueError("Incomplete source record")
        results[key]=record
    total={k:sum(row[k] for row in results.values()) for k in (
          "source_s","seeds","passes","segments","waits","waits_s","tracking_s","elapsed_s")}
    total.update({k:max(row[k] for row in results.values()) for k in ("frames","pixels","peak_bytes","max_wait_s")})
    if (total["passes"],total["seeds"])!=(7,73):
        raise ValueError("Incomplete coverage")
    return dict(totals=total,records=results,previous=prior,code=digest(Path(__file__)),
       receipt=digest(OUT/"receipts.json"),commercial_release=False,hardware_verified=False)


if __name__=="__main__":
    result=compare()
    if sys.argv[1:]==["--verify"]:
        if load(SCORE)!=result:
            raise ValueError("Modified summary")
    elif not sys.argv[1:]:
        if SCORE.exists():
            raise ValueError("Existing output")
        write(SCORE,result)
    else:
        raise ValueError("Unsupported arguments")
    print(result["totals"])
