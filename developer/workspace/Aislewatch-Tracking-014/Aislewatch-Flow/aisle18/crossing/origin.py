"""O18. Check whether the observed texture actually emerged from the shelf."""
import csv,time,sys
from collections import deque
from pathlib import Path
from threading import Event
import cv2 as cv
import numpy as np
from .flow import Flow,frames,inputs,RATE,CASES,STUDY,digest,write,read,compare,operating_metrics


def support(model,buf,event):
    now = buf[-1]
    col = round(event["x"]*(model.w-1))
    mask = model.region.copy()
    mask[:, :max(0,col-17)] = 0
    mask[:, col+18:] = 0
    pts = cv.goodFeaturesToTrack(now,70,.014,3,mask=mask,blockSize=3)
    if pts is None:
        return 0
    ok = np.ones(len(pts),bool)
    seen = np.zeros(len(pts),bool)
    start = pts[:,0,1].copy()
    opts = dict(winSize=(13,13),maxLevel=2,criteria=(3,15,.015))
    for older in reversed(list(buf)[:-1]):
        q,v,e = cv.calcOpticalFlowPyrLK(now,older,pts,None,**opts)
        back,w,_ = cv.calcOpticalFlowPyrLK(older,now,q,None,**opts)
        ok &= ((v[:,0]>0)&(w[:,0]>0)&(e[:,0]<30)&(np.linalg.norm((pts-back)[:,0,:],axis=1)<1.3))
        x,y = q[:,0,:].T
        lip = model.lip[np.clip(x.round().astype(int),0,model.w-1)]
        seen |= ok&(lip>0)&(y+model.lo<=lip+5.5)&(start-y>=5.5)
        pts,now = q,older
    return int(seen.sum())


def freeze():
    old = read(STUDY/"flow"/"predictions.json")
    if old!={k:digest(STUDY/"flow"/(k+".json")) for k in CASES}:
        raise ValueError("Changed proposals")
    return dict(source=old,code=digest(Path(__file__)),helper=digest(Path(__file__).with_name("flow.py")),
                plan=digest(STUDY/"ORIGIN-PLAN.md"),cv=cv.__version__,research_only=True)


def run(media,out):
    cv.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    initial = freeze()
    write(out/"freeze.json",initial)
    for name,(end,_) in CASES.items():
        start = time.perf_counter()
        video,zones = inputs(media,name)
        original = read(STUDY/"flow"/(name+".json"))
        if digest(video)!=original["source_sha256"]:
            raise ValueError("Source mismatch")
        proposals = original["proposals"]
        pending = deque(proposals)
        buf = deque(maxlen=10)
        count = 0
        for t,im,_ in frames(video,Event(),30,1800):
            if t<.5:
                continue
            if t>=end:
                break
            if round((t-.5)*30)%2:
                continue
            if abs(t-(.5+count/RATE))>1e-5:
                raise ValueError("Frame mismatch")
            if not count:
                model = Flow(im,[z["box"] for z in zones])
            count += 1
            buf.append(model.plate(im))
            while pending and abs(pending[0]["seconds"]-t)<1e-5:
                event = pending.popleft()
                n = support(model,buf,event)
                event.update(flow_temporal=event["temporal"],origin_count=n,origin=n>=3,
                             temporal=event["temporal"] and n>=3)
        if pending or count!=original["samples"]:
            raise ValueError("Incomplete sequence")
        write(out/(name+".json"),dict(proposals=proposals,source_sha256=digest(video),
               elapsed_s=time.perf_counter()-start,samples=count,alerts_enabled=False,research_only=True))
    if freeze()!=initial:
        raise ValueError("Runner changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def score(out,verify=False):
    if read(out/"freeze.json")!=freeze() or read(out/"predictions.json")!={k:digest(out/(k+".json")) for k in CASES}:
        raise ValueError("Prediction mismatch")
    rows,_ = compare(STUDY/"flow")
    events = {k+".mp4":read(out/(k+".json"))["proposals"] for k in CASES}
    for row in rows:
        a,b = float(row["start"]),float(row["end"])
        selected = [e for e in events[row["file"]] if a<=e["seconds"]<b]
        row["origin"] = sum(e["origin"] for e in selected)
        row["origin_joint"] = sum(e["temporal"] for e in selected)
    report = {}
    for key in (*CASES,"pooled"):
        valid = [r for r in rows if r["label"] in ("yes","no") and (key=="pooled" or r["file"]==key+".mp4")]
        report[key] = {k:operating_metrics([r["label"]=="yes" for r in valid],[int(r[k])>0 for r in valid])
                       for k in ("v16","flow_temporal","origin","origin_joint")}
    report.update(status="NO-GO",research_only=True,uncertain=2,
                  regressions=[r for r in rows if r["case"] in ("M1F23","M10F18")])
    if verify:
        if read(out/"summary.json")!=report or list(csv.DictReader((out/"windows.csv").read_text().splitlines()))!=[{k:str(v) for k,v in r.items()} for r in rows]:
            raise ValueError("Changed report")
        print("Verified O18 development comparison. NO-GO.")
        return
    with (out/"windows.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out/"summary.json",report)
    print(report["pooled"])


if __name__=="__main__":
    {"run":run,"score":score,"verify":lambda p:score(p,True)}[sys.argv[1]](*map(Path,sys.argv[2:]))
