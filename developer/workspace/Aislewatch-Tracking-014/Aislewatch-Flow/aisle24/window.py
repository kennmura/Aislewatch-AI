"""W24. Chunked measurements in retired replay. No operational decision path."""
from pathlib import Path
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from unittest.mock import patch
from time import perf_counter
import sys
import cv2 as cv
from aisle21 import parallel as p
from aisle18.replay import APP,load,write,digest,memory,RUNS

HERE=RUNS/"window24"
BATCH=5
HISTORY=p.BACK
LIMIT=176*1024**2
ORIGINAL=p.stamp
MODEL=APP.parents[4]/"nano2"
MEDIA=APP.parents[5]/"v16/freshA"


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),
                history=HISTORY,batch=BATCH,workers=p.WORKERS,limit=LIMIT,
                previous=ORIGINAL(),commercial_release=False)


def advance(job):
    net,seed,params,observations,limit=job
    record={"points":[]}
    if seed is not None:
        im,box=seed
        net=cv.TrackerNano_create(params)
        net.init(im,box)
    for t,frame in observations:
        if t>limit or not p.nano.update(net,t,frame,record):
            return None,record["points"]
    return net,record["points"]


def barrier(pool,history,chunk,pending,active,rows,params):
    todo=[]
    active_ids=[]
    for idx,(net,limit) in active.items():
        active_ids.append((idx,True,limit))
        todo.append((net,None,None,chunk,limit))
    for j,(t,im) in enumerate(chunk):
        if pending and t>pending[0]["seed_time"]+1e-5:
            raise ValueError("Missed seed")
        while pending and abs(t-pending[0]["seed_time"])<1e-5:
            seed=pending.popleft()
            box=p.nano.pixel(seed["box"],im)
            row={k:v for k,v in seed.items() if k!="box"}
            row.update(points=[[t,*p.nano.xyxy(box,im),1.]],disputes=[])
            ix=len(rows)
            rows.append(row)
            old=tuple((at,a) for at,a in reversed((history+chunk[:j])[-HISTORY:])
                       if at>=seed["begin"]-.5)
            future=chunk[j+1:]
            bound=seed["proposal_end"]+9.
            todo.append((None,(im,box),params,old,float("inf")))
            active_ids.append((ix,False,bound))
            todo.append((None,(im,box),params,future,bound))
            active_ids.append((ix,True,bound))
    next_jobs={}
    for (ix,forward,bound),(net,points) in zip(active_ids,pool.map(advance,todo),strict=True):
        if forward and net is not None:
            next_jobs[ix]=net,bound
        rows[ix]["points"].extend(points)
    return next_jobs,len(todo)


def replay(path,end,rate,params,seeds,report):
    if rate!=10 or cv.getNumThreads()!=1:
        raise ValueError("Concurrency or rate changed")
    start=perf_counter()
    history=()
    new=[]
    active={}
    pending=deque(sorted(seeds,key=lambda v:v["seed_time"]))
    for seed in pending:
        p.span(seed,end)
    tracks=[]
    count=high=peak=queued=net_high=0
    times=[]
    shape=None
    with ThreadPoolExecutor(max_workers=p.WORKERS) as pool:
        for t,im,dt in p.nano.frames(path,Event(),rate,1800):
            if t<.5:
                continue
            if t>=end:
                break
            if abs(t-(count+5)/10)>1e-5 or abs(dt-1/30)>1e-6:
                raise ValueError("Missing position")
            if shape is None:
                shape=im.shape,im.dtype
            if (im.shape,im.dtype)!=shape:
                raise ValueError("Changed image")
            im.flags.writeable=False
            count+=1
            new.append((t,im))
            high=max(high,len(history)+len(new))
            peak=max(peak,im.nbytes*high)
            if peak>LIMIT:
                raise ValueError("Buffer limit")
            if len(new)<BATCH and count<(end-.5)*10:
                continue
            before=perf_counter()
            active,queued_now=barrier(pool,history,tuple(new),pending,active,tracks,params)
            times.append(perf_counter()-before)
            queued=max(queued,queued_now)
            net_high=max(net_high,len(active))
            history=(history+tuple(new))[-HISTORY:]
            new.clear()
    if pending or new or count!=(end-.5)*10 or len(tracks)!=len(seeds) or not times:
        raise ValueError("Incomplete source")
    for row in tracks:
        row["points"].sort(key=lambda v:v[0])
    elapsed=perf_counter()-start
    report.append(dict(samples=count,tracks=len(tracks),job_peak=queued,max_forward=net_high,
             chunks=len(times),high=high,tracked_pixel_bytes=peak,elapsed_s=elapsed,peak_bytes=memory(),
             max_barrier_s=max(times),barrier_compute_s=sum(times)))
    print("retained images",high,peak,"seeds",len(tracks),"time",round(elapsed,2),flush=True)
    return dict(samples=count,rate=10,tracks=tracks,elapsed_s=elapsed,process_peak_bytes=memory(),
                source_sha256=digest(path),assisted=False,research_only=True,alerts=False)


def run():
    if sys.argv[1:]:
        raise ValueError("No new input permitted")
    with patch.object(p,"replay",replay),patch.object(p,"stamp",stamp):
        p.run(MEDIA,MODEL,HERE/"pred")


if __name__=="__main__":
    run()
