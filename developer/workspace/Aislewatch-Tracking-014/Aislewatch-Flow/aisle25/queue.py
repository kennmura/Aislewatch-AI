"""Independent reverse tasks and bounded forward segments. No stream adapter."""
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter
from unittest.mock import patch
import sys
import cv2 as cv
from aisle24 import window as w
from aisle18.replay import RUNS,digest,memory

p=w.p
HERE=RUNS/"queue25"
WIDTH=40
LIMIT=w.LIMIT


def stamp():
    return dict(code=digest(Path(__file__)),previous=w.stamp(),width=WIDTH,
        plan=digest(HERE/"PLAN.md"),limit=LIMIT,commercial_release=False)


def tasks(seeds,end):
    parts=[]
    for ix,seed in enumerate(seeds):
        low,high=p.span(seed,end)
        tick=round(seed["seed_time"]*10)
        if abs(seed["seed_time"]-tick/10)>1e-5:
            raise ValueError("Unrepresentable seed")
        while low<tick and low/10<seed["begin"]-.5-1e-5:
            low+=1
        parts.append((tick,ix,low,"reverse"))
        stop=min(high,tick+WIDTH)
        parts.append((stop,ix,tick,"first"))
        while stop<high:
            start=stop+1
            stop=min(high,stop+WIDTH)
            parts.append((stop,ix,start,"continue"))
    return sorted(parts)


def work(segment,mode,seed,params,prev):
    if mode=="continue":
        # Only a strictly earlier, already submitted segment of the same track.
        net=prev.result()[0]
        if net is None:
            return None,[]
        return w.advance((net,None,None,segment,seed["proposal_end"]+9.))
    if mode=="reverse":
        (when,im)=segment[-1]
        views=tuple((t,f) for t,f in reversed(segment[:-1]) if t>=seed["begin"]-.5)
        bound=float("inf")
    else:
        when,im=segment[0]
        views=segment[1:]
        bound=seed["proposal_end"]+9.
    if abs(when-seed["seed_time"])>1e-5:
        raise ValueError("Bad seed frame")
    box=p.nano.pixel(seed["box"],im)
    net,pts=w.advance((None,(im,box),params,views,bound))
    if mode=="reverse":
        pts.append([when,*p.nano.xyxy(box,im),1.])
        return None,pts
    return net,pts


def replay(path,end,rate,params,seeds,report):
    if rate!=10 or cv.getNumThreads()!=1:
        raise ValueError("Unexpected rate or concurrency")
    start=perf_counter()
    order=sorted(seeds,key=lambda s:s["seed_time"])
    rows=[dict({k:v for k,v in item.items() if k!="box"},points=[],disputes=[]) for item in order]
    waiting=deque(tasks(order,end))
    total=len(waiting)
    uses=Counter(k for hi,_,lo,_ in waiting for k in range(lo,hi+1))
    worklist=deque()
    images={}
    last={}
    remaining=Counter(ix for _,ix,_,mode in waiting if mode!="reverse")
    count=peak=jobs=waits=finished=0
    shape=None
    longest=blocked=0.
    def drain():
        nonlocal waits,blocked,longest,finished
        ix,lo,hi,future=worklist.popleft()
        waits+=int(not future.done())
        t0=perf_counter()
        net,points=future.result()
        dt=perf_counter()-t0
        longest=max(longest,dt)
        blocked+=dt
        rows[ix]["points"].extend(points)
        for k in range(lo,hi+1):
            uses[k]-=1
            if uses[k]==0:
                del uses[k]
                del images[k]
        finished+=1
    with ThreadPoolExecutor(max_workers=p.WORKERS) as pool:
        for when,frame,period in p.nano.frames(path,Event(),rate,1800):
            if when<.5:
                continue
            if when>=end:
                break
            tick=count+5
            if not (abs(when-tick/10)<=1e-5 and abs(period-1/30)<=1e-6):
                raise ValueError("Missing frame")
            count+=1
            if shape is None:
                shape=(frame.shape,frame.dtype,frame.nbytes)
            if shape!=(frame.shape,frame.dtype,frame.nbytes):
                raise ValueError("Format changed")
            while worklist and worklist[0][-1].done():
                drain()
            if tick not in uses:
                continue
            while worklist and (len(images)+1)*frame.nbytes>LIMIT:
                drain()
            if (len(images)+1)*frame.nbytes>LIMIT:
                raise ValueError("Pixel limit")
            frame.flags.writeable=False
            images[tick]=(when,frame)
            peak=max(peak,len(images))
            while waiting and waiting[0][0]==tick:
                hi,ix,lo,mode=waiting.popleft()
                if len(worklist)>=p.WORKERS:
                    drain()
                task=pool.submit(work,tuple(images[k] for k in range(lo,hi+1)),
                         mode,order[ix],params,last[ix] if mode=="continue" else None)
                if mode!="reverse":
                    remaining[ix]-=1
                    if remaining[ix]:
                        last[ix]=task
                    else:
                        last.pop(ix,None)
                        del remaining[ix]
                worklist.append((ix,lo,hi,task))
                jobs=max(jobs,len(worklist))
        while worklist:
            drain()
    if (count!=(end-.5)*10 or uses or images or waiting or finished!=total or last or remaining):
        raise ValueError("Incomplete replay")
    for item in rows:
        item["points"].sort(key=lambda pt:pt[0])
    elapsed=perf_counter()-start
    report.append(dict(samples=count,tracks=len(order),segments=total,peak_frames=peak,job_peak=jobs,
          tracked_pixel_bytes=peak*shape[2],elapsed_s=elapsed,peak_bytes=memory(),waits=waits,
          blocked_s=blocked,max_wait_s=longest))
    print("spans",total,"seeds",len(rows),"frames",peak,"seconds",round(elapsed,2),flush=True)
    return dict(samples=count,rate=10,tracks=rows,elapsed_s=elapsed,process_peak_bytes=memory(),
            source_sha256=digest(path),assisted=False,research_only=True,alerts=False)


if __name__=="__main__":
    if sys.argv[1:]:
        raise ValueError("Fixed private retired study only")
    with patch.object(p,"replay",replay),patch.object(p,"stamp",stamp):
        p.run(w.MEDIA,w.MODEL,HERE/"pred")
