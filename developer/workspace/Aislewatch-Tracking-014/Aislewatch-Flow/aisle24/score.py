"""W24. Check every old output, including the original payloads."""
import sys
import math
from pathlib import Path
from aisle21 import parallel_score as prior
from aisle20 import fast_score
from . import window as w
from aisle18.replay import CASES,digest,write,load
from aisle18.measure import verified

OUT=w.HERE/"pred"


def validate(rows,end):
    n=(end-.5)*10
    if not rows or n<=0 or not n.is_integer():
        raise ValueError("Missing timing evidence")
    for row in rows:
        if (not all(type(row[k]) is int and row[k]>=0 for k in
                 ("samples","chunks","high","tracks","job_peak","max_forward","tracked_pixel_bytes","peak_bytes"))
              or not all(type(row[k]) in (float,int) and math.isfinite(row[k]) and row[k]>0
                     for k in ("elapsed_s","max_barrier_s","barrier_compute_s"))):
            raise ValueError("Incomplete measurement")
        if (row["samples"]!=n or row["chunks"]!=math.ceil(n/w.BATCH) or
            row["high"]!=min(n,w.HISTORY+w.BATCH) or
            row["tracked_pixel_bytes"]!=row["high"]*920*680*3 or row["tracked_pixel_bytes"]>w.LIMIT or
            row["peak_bytes"]<row["tracked_pixel_bytes"] or
            (row["tracks"]>0 and row["job_peak"]<2) or
            not 0<=row["max_forward"]<=row["tracks"] or not 0<=row["job_peak"]<=2*row["tracks"] or
            not 0<=row["max_barrier_s"]<=row["barrier_compute_s"]<=row["elapsed_s"]):
            raise ValueError("Unsupported history claim")


def compare():
    old=w.p.HERE/"run"
    previous=prior.check(old)
    if previous!=load(w.p.HERE/"comparison.json") or load(OUT/"contract.json")!=w.stamp():
        raise ValueError("Changed reference")
    receipts=load(OUT/"receipts.json")
    if (receipts["engine"]!=digest(OUT/"engine/predictions.json") or
            len(receipts["timing"])!=len(CASES)):
        raise ValueError("Bad receipt")
    raw=fast_score.compare(OUT/"engine")
    records={}
    for ix,(source,(end,_)) in enumerate(CASES.items()):
        a=verified(old/"engine/native",source)
        b=verified(OUT/"engine/native",source)
        if not w.p.fast.same_payload(a,b):
            raise ValueError("Changed predictions")
        key=source+"-strong.json"
        if not w.p.fast.same_payload(load(old/"engine"/key),load(OUT/"engine"/key)):
            raise ValueError("Changed product localization")
        ref=previous["records"][source]
        timefile=OUT/("timing"+str(ix+1)+".json")
        if digest(timefile)!=receipts["timing"][ix]:
            raise ValueError("Changed timing receipt")
        details=load(timefile)
        log=details["steps"]
        if len(log)!=ref["steps"] or details["source"]!=b["source_sha256"]:
            raise ValueError("Missing tracking step")
        old_log=load(old/timefile.name)["steps"]
        if [v["tracks"] for v in old_log]!=[v["tracks"] for v in log]:
            raise ValueError("Changed number of tracks")
        validate(log,end)
        peak=max(v["tracked_pixel_bytes"] for v in log)
        if peak>=ref["max_queue_pixels_bytes"]:
            raise ValueError("No buffer reduction")
        records[source]=dict(seconds=end,elapsed_s=b["elapsed_s"],T21_elapsed_s=ref["elapsed_s"],
              F20_elapsed_s=ref["previous_s"],peak_bytes=b["peak_bytes"],T21_peak=ref["peak_bytes"],
              buffer_bytes=peak,T21_buffer_bytes=ref["max_queue_pixels_bytes"],
              jobs=ref["jobs"],steps=len(log),max_barrier_s=max(v["max_barrier_s"] for v in log),
              tracking_s=sum(v["elapsed_s"] for v in log),T21_tracking_s=ref["tracking_s"])
    if (raw["totals"]["observations"]!=3080 or raw["totals"]["tracks"]!=23 or
        sum(v["jobs"] for v in records.values())!=73):
        raise ValueError("Lost comparison")
    return dict(records=records,observations=3080,tracks=23,code=digest(Path(__file__)),
                receipt=digest(OUT/"receipts.json"),commercial_release=False,hardware_verified=False)


if __name__=="__main__":
    out=w.HERE/"score.json"
    summary=compare()
    if sys.argv[1:]==["--verify"]:
        if summary!=load(out):
            raise ValueError("Mismatch")
    elif not sys.argv[1:]:
        write(out,summary)
    else:
        raise ValueError("Invalid command")
    print(summary)
