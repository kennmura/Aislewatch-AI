"""O20. Test full trajectories initialized by a compact cluster crossing a shelf surface."""
from collections import deque,defaultdict
from pathlib import Path
from threading import Event
import time,sys
import numpy as np
import cv2 as cv
from aisle18 import nano,repeat,measure as m
from aisle18.replay import STUDY,RUNS,CASES,Surface,digest,frames,inputs,load,write,memory
from aisle19 import full


HERE=RUNS/"onset20"
ARMS=("early","peak")


def cluster(xy,uv,x,y,s):
    dx,dy=uv.T
    keep=((dy>s*.06)&(dy>abs(dx)*.55)&(np.hypot(dx,dy)<1.35*s)
          &(abs(xy[:,0]-x)<1.1*s)&(abs(xy[:,1]-y-.25*s)<.7*s))
    xy,uv=xy[keep],uv[keep]
    if len(uv)<4:
        return
    # Require spatial and motion agreement about a measured sample.
    d=np.linalg.norm(xy[:,None,:]-xy,axis=-1)
    v=np.linalg.norm(uv[:,None,:]-uv,axis=-1)
    near=(d<.6*s)&(v<.12*s)
    strength=near.sum(1)
    weight=strength/(1+np.hypot(xy[:,0]-x,xy[:,1]-y)/s)
    center=int(weight.argmax())
    if strength[center]<4:
        return
    good=near[center]
    mx,my=np.median(xy[good],axis=0)
    vx,vy=np.median(uv[good],axis=0)
    return dict(x=float(mx),y=float(my),dx=float(vx),dy=float(vy),
                count=int(good.sum()),score=float(weight[center]))


def localize(bg,a,b,x,y,s):
    h,w=a.shape
    l,r=max(0,x-3*s),min(w,x+3*s)
    top,bottom=max(0,y-2*s),min(h,y+3*s)
    crop=lambda z:z[top:bottom,l:r]
    change=cv.absdiff(crop(a),crop(bg))
    mask=cv.dilate(np.uint8(change>28),np.ones((5,5),np.uint8))
    p=cv.goodFeaturesToTrack(crop(a),240,.018,max(3,s//11),mask=mask)
    if p is None:
        return
    opts=dict(winSize=(15,15),maxLevel=2,criteria=(3,18,.015))
    q,ok,err=cv.calcOpticalFlowPyrLK(crop(a),crop(b),p,None,**opts)
    old,back,_=cv.calcOpticalFlowPyrLK(crop(b),crop(a),q,None,**opts)
    valid=((ok[:,0]>0)&(back[:,0]>0)&(err[:,0]<30)&
           (np.linalg.norm((old-p)[:,0,:],axis=-1)<1.3))
    return cluster(p[valid,0,:]+[l,top],(q-p)[valid,0,:],x,y,s)


def choose(candidates,method):
    if method not in ARMS:
        raise ValueError("Unknown selector")
    key=(lambda p:p["t"]) if method=="early" else (lambda p:-p["score"])
    return min(candidates,key=key,default=None)


def scan(video,zones,end,prior):
    events=[e for e in prior["proposals"] if e["temporal"]]
    proposals={}
    for event,tr in zip(events,prior["tracks"],strict=True):
        if event["seconds"]!=tr["proposal"]:
            raise ValueError("Unstable mapping")
        proposals[tr["item_id"]]=event
    series=defaultdict(list)
    history=deque(maxlen=3)
    n=0
    for t,im,p in frames(video,Event(),30,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-(.5+n/30))>1e-6 or abs(p-1/30)>1e-6:
            raise ValueError("Clock discontinuity")
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        if not n:
            bg=gray
            cam=Surface(im,[z["box"] for z in zones])
        n+=1
        history.append((t,gray))
        if n%3!=0:
            continue
        at,a=history[0]
        for key,e in proposals.items():
            if not -.6<=at-e["seconds"]<=.3:
                continue
            x=round(e["x"]*(cam.w-1))
            lip=int(cam.lip[x])
            if lip:
                z=localize(bg,a,gray,x,lip,cam.size)
                if z:
                    series[key].append(dict(z,t=at,lip=lip))
    if n!=(end-.5)*30:
        raise ValueError("Truncated input")
    seeds={}
    index={tag:{} for tag in ARMS}
    for tag in ARMS:
        for key,e in proposals.items():
            z=choose(series[key],tag)
            if z is None:
                continue
            x,y,r=z["x"],z["y"],cam.size/2
            box=[max(0,(x-r)/cam.w),max(0,(y-r)/cam.h),min(1,(x+r)/cam.w),min(1,(y+r)/cam.h)]
            uid=key+"@"+str(round(z["t"]*10))
            index[tag][key]=uid
            seeds[uid]=dict(item_id=uid,proposal=e["seconds"],proposal_end=e["end"],temporal=True,
                            begin=max(0,z["t"]-4.5),seed_time=z["t"],box=box)
    return dict(series),index,list(seeds.values())


def stamp():
    return dict(plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),cv=cv.__version__,
                strong=digest(STUDY/"rerun"/"predictions.json"),reference=digest(full.HERE/"native"/"predictions.json"),
                nano=nano.PIN[2],modules=[digest(Path(m.__file__)) for m in (nano,repeat)])


def run(media,models,out):
    cv.setNumThreads(1)
    params=nano.config(models,2)
    freeze=stamp()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",freeze)
    for k,(end,_) in CASES.items():
        start=time.perf_counter()
        video,zones=inputs(media,k)
        prior=m.verified(STUDY/"rerun",k)
        series,index,seeds=scan(video,zones,end,prior)
        print(k,len(seeds),len(series),time.perf_counter()-start,flush=True)
        tracks=nano.replay(video,end,10,params,seeds)["tracks"]
        flags=repeat.flags(video,zones,end,tracks)["marks"]
        record=dict(source_sha256=digest(video),series=series,index=index,tracks=tracks,
                    elapsed_s=time.perf_counter()-start,peak_bytes=memory(),flags=flags,
                    research_only=True,alerts=False,staff=None,placement=None,commercial_release=False)
        write(out/(k+".json"),record)
        print(k,len(tracks),record["elapsed_s"],record["peak_bytes"],flush=True)
    nano.config(models,2)
    if stamp()!=freeze:
        raise ValueError("Modified inputs")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
