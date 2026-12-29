"""F18, directional motion of tracked merchandise texture near a shelf."""
import csv
import sys
import time
import math
from pathlib import Path
from threading import Event
import cv2 as cv
import numpy as np
from edge.pilot import frames
from aisle17.temporal import Surface,operating_metrics
from aisle17.temporal_eval import CASES,digest,write,inputs,ROOT
from .__main__ import STUDY,read,RATE
from . import __file__ as parameters


class Flow:
    def __init__(self,img,zones):
        front = Surface(img,zones)
        self.hw = img.shape
        self.w = round(front.w*22/front.size)
        self.h = round(front.h*22/front.size)
        if not 40<=self.w<=1250:
            raise ValueError("Unsupported aspect ratio")
        self.lip = front.lip[np.linspace(0,front.w-1,self.w).round().astype(int)]*self.h/front.h
        self.lo = max(0,int(self.lip[self.lip>0].min())-40)
        self.hi = min(self.h,int(self.lip.max())+60)
        delta = np.arange(self.lo,self.hi)[:,None]-self.lip
        self.region = np.uint8((self.lip>0)&(delta>=-17)&(delta<=40))*255
        self.base = self.plate(img)
        self.old = self.base
        self.times = []
        self.data = []

    def plate(self,img):
        return cv.cvtColor(cv.resize(img,(self.w,self.h),interpolation=cv.INTER_AREA)[self.lo:self.hi],cv.COLOR_BGR2GRAY)

    def step(self,t,img):
        if (img.shape!=self.hw or len(self.times)>=2400 or not math.isfinite(t) or
              (self.times and abs(t-self.times[-1]-1/RATE)>1e-5)):
            raise ValueError("Session changed")
        self.times.append(t)
        now = self.plate(img)
        delta = cv.absdiff(self.old,self.base)
        changed = cv.dilate(np.uint8(delta>28),np.ones((7,7),np.uint8))
        mask = self.region*changed
        q = cv.goodFeaturesToTrack(self.old,350,.014,3,mask=mask,blockSize=3)
        self.data.append(np.zeros((2,self.w),np.float32))
        if q is not None:
            opts = dict(winSize=(13,13),maxLevel=2,criteria=(3,15,.015))
            f,valid,e = cv.calcOpticalFlowPyrLK(self.old,now,q,None,**opts)
            back,ok,_ = cv.calcOpticalFlowPyrLK(now,self.old,f,None,**opts)
            x,y = ((q+f)*.5).reshape(-1,2).T
            u,v = (f-q).reshape(-1,2).T
            idx = np.clip(x.round().astype(int),0,self.w-1)
            dist = y+self.lo-self.lip[idx]
            use = ((valid[:,0]>0)&(ok[:,0]>0)&(e[:,0]<30)&(np.linalg.norm((q-back)[:,0,:],axis=1)<1.3)
                   &(self.lip[idx]>0)&(dist>=-3)&(dist<26)&(np.abs(v)>=1.5)
                   &(np.abs(v)>=np.abs(u)*.45)&(np.hypot(u,v)<34))
            for direction,accept in enumerate((v<0,v>0)):
                hist = np.bincount(idx[use&accept],minlength=self.w)
                self.data[-1][direction,:] = np.convolve(hist,np.ones(33),mode="same")
        self.old = now

    def events(self):
        z = np.asarray(self.data)
        before,after = z[:,0,:],z[:,1,:]
        peaks = cv.dilate(after,np.ones((7,35),np.uint8))
        maxima = np.argwhere((after==peaks)&(after>=3))
        events = []
        for j,col in sorted(maxima,key=lambda p:-after[tuple(p)]):
            # Locate the center of the spatial plateau.
            masses = np.flatnonzero(after[j]==after[j,col])
            x = int(np.median(masses[np.abs(masses-col)<22]))
            if self.lip[x]<=0:
                continue
            t = self.times[j]
            if any(abs(t-e["seconds"])<1. and abs(x-e["x"]*(self.w-1))<35 for e in events):
                continue
            left,right = max(0,x-33),min(self.w,x+34)
            a,b = max(0,j-round(2.5*RATE)),max(0,j-2)
            incoming = before[a:b,left:right]
            pre = float(incoming.max(initial=0))
            post = float(after[j,col])
            first = int(a+np.unravel_index(incoming.argmax(),incoming.shape)[0]) if pre>=3 else max(0,j-RATE)
            moving = float(after[max(0,j-3):j+4,left:right].max(axis=1).sum())
            events.append(dict(x=x/(self.w-1),seconds=t,begin=self.times[first],end=t,
                               confirmed_at=self.times[min(j+3,len(self.times)-1)],
                               before=pre,after=post,mass=moving,peak=post>=4,
                               gain=post>pre,temporal=post>=4 and post>pre,score=post/(post+pre)))
        return sorted(events,key=lambda e:e["seconds"])


def freeze():
    return dict(code=digest(Path(__file__)),plan=digest(STUDY/"FLOW-PLAN.md"),
                parameters=digest(Path(parameters)), cv=cv.__version__,np=np.__version__,
                zones={k:digest(ROOT/(k+"-zones.json")) for k in CASES},
                controls=digest(STUDY/"replay"/"windows.csv"),research_only=True)


def replay(video,zones,end,stop):
    start = time.perf_counter()
    count = 0
    model = None
    for t,img,period in frames(video,stop,30,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if round((t-.5)*30)%2:
            continue
        if abs(t-(.5+count/RATE))>1e-5 or abs(period-1/30)>1e-5:
            raise ValueError("Unexpected sample")
        if model is None:
            model = Flow(img,[z["box"] for z in zones])
        model.step(t,img)
        count+=1
    if stop.is_set():
        raise InterruptedError()
    if count!=math.ceil((end-.5)*RATE):
        raise ValueError("Incomplete session")
    peak = None
    try:
        import psutil
        info = psutil.Process().memory_info()
        peak = getattr(info,"peak_wset",info.rss)
    except ImportError:
        pass
    events = model.events()
    return dict(proposals=events,samples=count,source_sha256=digest(video),
                elapsed_s=time.perf_counter()-start,process_peak_bytes=peak,alerts_enabled=False,
                research_only=True)


def run(media,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    initial = freeze()
    write(out/"freeze.json",initial)
    for name,(end,_) in CASES.items():
        result = replay(*inputs(media,name),end,Event())
        write(out/(name+".json"),result)
        print(name,len(result["proposals"]),result["elapsed_s"],result["process_peak_bytes"],flush=True)
    if freeze()!=initial:
        raise ValueError("Changed runner")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def compare(out):
    if read(out/"freeze.json")!=freeze() or read(out/"predictions.json")!={k:digest(out/(k+".json")) for k in CASES}:
        raise ValueError("Input mismatch")
    rows = list(csv.DictReader((STUDY/"replay"/"windows.csv").read_text().splitlines()))
    events = {k+".mp4":read(out/(k+".json"))["proposals"] for k in CASES}
    for r in rows:
        a,b = float(r["start"]),float(r["end"])
        selected = [e for e in events[r["file"]] if a<=e["seconds"]<b]
        r["flow"] = len(selected)
        for v in ("peak","gain","temporal"):
            r["flow_"+v] = sum(e[v] for e in selected)
    report = {}
    for group in (*CASES,"pooled"):
        valid = [r for r in rows if r["label"] in ("yes","no") and
                 (group=="pooled" or r["file"]==group+".mp4")]
        report[group] = {k:operating_metrics([r["label"]=="yes" for r in valid],
                                             [int(r[k])>0 for r in valid])
                         for k in ("v16","t1_motion","t3_temporal","temporal","flow","flow_peak","flow_gain","flow_temporal")}
    if len(rows)!=51 or len(valid)!=49:
        raise ValueError("Missing windows")
    report.update(research_only=True,status="NO-GO",uncertain=2,
                  regressions=[r for r in rows if r["case"] in ("M1F23","M10F18")])
    return rows,report


def score(out):
    rows,report = compare(out)
    with (out/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out/"summary.json",report)
    print(report["pooled"])
    print(report["regressions"])


def verify(out):
    rows,report = compare(out)
    if (read(out/"summary.json")!=report or list(csv.DictReader((out/"windows.csv").read_text().splitlines()))
            !=[{k:str(v) for k,v in r.items()} for r in rows]):
        raise ValueError("Saved report mismatch")
    print("Verified F18 development comparison. NO-GO.")


if __name__=="__main__":
    {"run":run,"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
