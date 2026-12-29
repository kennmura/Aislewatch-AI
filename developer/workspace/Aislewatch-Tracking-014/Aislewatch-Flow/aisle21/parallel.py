"""T21 bounded offline chronology experiment. Same Q19 model, no new training data."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch
import sys,time
import cv2 as cv
from aisle18 import nano
from aisle18.replay import RUNS,CASES,memory,digest,load,write
from aisle19 import full
from aisle20 import fast,fast_score

HERE=RUNS/"parallel21"
BUDGET=512*1024**2
WORKERS=4
PER_JOB=200
BACK=74


def directions(p,window,params):
    idx=[i for i,(t,im) in enumerate(window) if abs(t-p["seed_time"])<1e-5]
    if len(idx)!=1:
        raise ValueError("Missing seed")
    i=idx[0]
    t,im=window[i]
    box=nano.pixel(p["box"],im)
    row={k:v for k,v in p.items() if k!="box"}
    row.update(points=[[t,*nano.xyxy(box,im),1.]],disputes=[])
    back=window[max(0,i-BACK):i][::-1]
    after=window[i+1:]
    for seq,reverse in ((back,True),(after,False)):
        tr=cv.TrackerNano_create(params)
        tr.init(im,box)
        for when,frame in seq:
            if reverse and when<p["begin"]-.5:
                break
            if not reverse and when>p["proposal_end"]+9.:
                break
            if not nano.update(tr,when,frame,row):
                break
    row["points"].sort(key=lambda pt:pt[0])
    return row


def span(p,end):
    a=p["seed_time"]
    if not (.5<=a<end and 0<=p["begin"]<=a and 0<=p["proposal_end"]<=end):
        raise ValueError("Unsupported proposal coordinates")
    first=max(5,round(a*10)-BACK)
    last=min(end*10-1,max(round(a*10),int((p["proposal_end"]+9.)*10+1e-6)))
    if last-first+1>PER_JOB:
        raise ValueError("History exceeds budget")
    return first,last


def replay(path,end,rate,params,seeds,report):
    if rate!=10 or cv.getNumThreads()!=1:
        raise ValueError("Unexpected concurrency")
    t0=time.perf_counter()
    order=sorted(seeds,key=lambda s:s["seed_time"])
    spans=[span(s,end) for s in order]
    todo=deque(sorted(range(len(order)),key=lambda i:spans[i][1]))
    jobs=deque()
    tracks=[None]*len(seeds)
    buf={}
    pins={}
    size=None
    high=bytes_peak=count=0
    def drain():
        ix,task=jobs.popleft()
        tracks[ix]=task.result()
        lo,hi=spans[ix]
        for k in range(lo,hi+1):
            pins[k]-=1
            if pins[k]==0:
                del pins[k]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for t,im,period in nano.frames(path,Event(),rate,1800):
            if t<.5:
                continue
            if t>=end:
                break
            n=count+5
            if abs(period-1/30)>1e-6 or abs(t-n/10)>1e-5:
                raise ValueError("Frame discontinuity")
            count+=1
            if size is None:
                size=im.nbytes
            if im.nbytes!=size:
                raise ValueError("Image size changed")
            if todo and min(spans[ix][0] for ix in todo)<=n:
                while (len(buf.keys()|pins.keys())+1)*size>BUDGET and jobs:
                    drain()
                if (len(buf.keys()|pins.keys())+1)*size>BUDGET:
                    raise ValueError("Pixel buffer budget")
                im.flags.writeable=False
                buf[n]=(t,im)
                bytes_peak=max(bytes_peak,len(buf.keys()|pins.keys())*size)
            while todo and spans[todo[0]][1]==n:
                while jobs and (jobs[0][1].done() or len(jobs)>=WORKERS):
                    drain()
                ix=todo.popleft()
                lo,hi=spans[ix]
                for k in range(lo,hi+1):
                    pins[k]=pins.get(k,0)+1
                jobs.append((ix,pool.submit(directions,order[ix],tuple(buf[k] for k in range(lo,hi+1)),params)))
                high=max(high,len(jobs))
            first=min((spans[ix][0] for ix in todo),default=n+1)
            for k in list(buf):
                if k<first:
                    del buf[k]
        while jobs:
            drain()
    if pins or todo or count!=(end-.5)*10 or any(x is None for x in tracks):
        raise ValueError("Incomplete worker job")
    elapsed=time.perf_counter()-t0
    report.append(dict(samples=count,tracks=len(tracks),enqueued_peak=high,tracked_pixel_bytes=bytes_peak,
                        elapsed_s=elapsed,peak_bytes=memory()))
    print("tracking",len(tracks),high,bytes_peak,round(elapsed,2),flush=True)
    return dict(samples=count,rate=10,tracks=tracks,elapsed_s=elapsed,process_peak_bytes=memory(),
                source_sha256=digest(path),assisted=False,research_only=True,alerts=False)


def stamp():
    return dict(base=fast.stamp(),plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),budget=BUDGET,
                workers=WORKERS,batch=PER_JOB,back=BACK,nano=digest(Path(nano.__file__)),
                research_only=True,commercial_release=False)


def run(media,models,target):
    target.mkdir(exist_ok=False)
    receipt=stamp()
    write(target/"contract.json",receipt)
    log=[]
    original=full.analyze
    def measured(*args):
        steps=[]
        with patch.object(nano,"replay",lambda *a:replay(*a,steps)):
            data=original(*args)
        log.append(dict(source=data["source_sha256"],steps=steps))
        write(target/("timing"+str(len(log))+".json"),log[-1])
        return data
    with patch.object(full,"analyze",measured):
        fast.run(media,models,target/"engine")
    if receipt!=stamp() or len(log)!=len(CASES):
        raise ValueError("Changed job")
    write(target/"receipts.json",dict(engine=digest(target/"engine"/"predictions.json"),
         timing=[digest(target/("timing"+str(i+1)+".json")) for i in range(len(log))]))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
