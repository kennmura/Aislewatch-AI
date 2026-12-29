"""Offline automatic item-link study on the retired 0.16 diagnostic only."""
from collections import deque
import csv
import json
import sys
import time
from pathlib import Path
from threading import Event
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from edge.pilot import frames
from aisle16.follow import Follow, iou, xyxy
from aisle16.history import normalize, as_size
from .temporal_eval import BASE, ROOT, digest, inputs, CASES, write
from .temporal import Surface


def snapshot(source):
    return {str(p.relative_to(ROOT.parent.parent)) if p.is_relative_to(ROOT.parent.parent)
            else p.name:digest(p) for p in [
        Path(__file__), ROOT.parent/"follow.py", ROOT.parent/"motion.py",
        ROOT.parent/"models"/"vit.onnx", ROOT.parent/"history.py",
        Path(__file__).with_name("temporal.py"), Path(__file__).with_name("temporal_eval.py"),
        source/"predictions.json", *[ROOT/(k+"-zones.json") for k in CASES]]}


def locate(buf, event, front, base):
    """Score directly observed, contrasting foreground at the calibrated exit."""
    s = front.size
    x = round(event["x"]*(front.w-1))
    y = int(front.lip[x])
    if y <= 0:
        return None
    best = None
    for t,im in buf:
        if not -.2 <= t-event["end"] <= .6:
            continue
        l, r = max(0, x-2*s),min(front.w, x+2*s)
        a, b = max(0,y-s),min(front.h,y+3*s)
        patch = im[a:b,l:r]
        mask = cv.GaussianBlur(cv.absdiff(patch,base[a:b,l:r]), (5,5),0).max(2)>32
        g = cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
        sat = cv.cvtColor(patch,cv.COLOR_BGR2HSV)[:,:,1]
        response = (mask*(.40+.95*(g>188)+.72*(sat>132)
                           +2.6*(cv.Canny(g,45,100)>0))).astype("f")
        yy,xx = np.mgrid[a:b,l:r]
        for size in (int(s*.85),int(s*1.25)):
            score = cv.boxFilter(response,-1,(size,size),borderType=cv.BORDER_CONSTANT)
            occupancy = cv.boxFilter(mask.astype("f"),-1,(size,size),borderType=cv.BORDER_CONSTANT)
            score -= (.17*np.abs((xx-x)/s)+.18*np.abs((yy-y)/s-.48)
                      +.12*abs(t-event["end"]))
            score[(occupancy < .48)|(yy < y-.1*s)] = -1
            _,v,_,(u,w) = cv.minMaxLoc(score)
            if v <= .1:
                continue
            box = (min(front.w-size,max(0,u+l-size//2)),
                   min(front.h-size,max(0,w+a-size//2)),size,size)
            if best is None or v>best[0]:
                best = (v,t,im,box)
    return best


class Route:
    def __init__(self, key, event, seed, buf, base):
        score,t,im,b = seed
        self.event = event
        self.end = event["end"]+9.
        self.row = dict(item_id=key, proposal=event["seconds"], seed_time=t,
                        image_score=score, points=[[t,*xyxy(b,im),1.]], disputes=[])
        for back in (True,False):
            self.track = Follow(im,b,transformer=True)
            self.track.base = base
            for stamp,img in (reversed(buf) if back else buf):
                if (back and event["begin"]-.5 <= stamp < t) or (not back and stamp>t):
                    self.step(stamp,img)
                    if self.track.missed >= 3:
                        break

    def step(self,t,im):
        pred = self.track.step(im)
        self.row["points"].append([t,*xyxy(pred[0],im),pred[1]]
                                  if pred else [t,None,None,None,None,0.])


def replay(video, zones, events, end, stop):
    start = time.perf_counter()
    pending = deque(sorted((e for e in events if e["temporal"]),key=lambda e:e["end"]))
    active, tracks, missed = [], [], []
    buf = deque(maxlen=74)
    count = 0
    for t,im,_ in frames(video,stop,10,1800):
        if t < .5:
            continue
        if t >= end:
            break
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
        count += 1
        buf.append((t,im))
        active = [a for a in active if t <= a.end and a.track.missed < 3]
        for route in active:
            route.step(t,im)
        while pending and t+1e-6 >= pending[0]["end"]+.6:
            e = pending.popleft()
            seed = locate(buf,e,front,base)
            if seed is None:
                missed.append(e["seconds"])
                continue
            route = Route(f"auto-{len(tracks)+1}",e,seed,buf,base)
            active.append(route)
            tracks.append(route.row)
    if count != (end-.5)*10 or stop.is_set():
        raise ValueError("Incomplete replay")
    missed.extend(e["seconds"] for e in pending)
    seen = {}
    for tr in tracks:
        tr["points"].sort(key=lambda p:p[0])
        for t,l,y,r,b,conf in tr["points"]:
            if l is None:
                continue
            rect = as_size((l,y,r,b))
            for other,box in seen.setdefault(t,[]):
                if iou(rect,box) >= .55:
                    other["disputes"].append(t)
                    tr["disputes"].append(t)
            seen[t].append((tr,rect))
    return dict(tracks=tracks, no_seed=missed, samples=count, elapsed_s=time.perf_counter()-start,
                assisted=False, source_sha256=digest(video))


def run(media, source, out):
    cv.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    receipt = snapshot(source)
    write(out/"freeze.json",receipt)
    hashes = json.loads((source/"predictions.json").read_text())
    for key,(end,_) in CASES.items():
        video,zones = inputs(media,key)
        p = source/(key+".json")
        if digest(p)!=hashes[key]:
            raise ValueError("Modified proposals")
        data = json.loads(p.read_text())
        if data["source_sha256"] != digest(video):
            raise ValueError("Unexpected media")
        result = replay(video,zones,data["proposals"],end,Event())
        write(out/p.name,result)
        print(key,len(result["tracks"]),len(result["no_seed"]),result["elapsed_s"],flush=True)
    if receipt != snapshot(source):
        raise ValueError("Changed tracker")
    write(out/"predictions.json",{key:digest(out/(key+".json")) for key in CASES})


def overlap(track, row):
    hits = []
    seconds = []
    for phase in ("source", "carry"):
        t = float(row[phase+"_frame"])/float(row["fps"])
        seconds.append(t)
        truth = as_size(normalize(row,phase))
        hits.append(max((iou(as_size(p[1:5]),truth) for p in track["points"]
                         if p[1] is not None and abs(p[0]-t)<=.10000001), default=0.))
    a,b = seconds
    conflict = any(a<=t<=b for t in track.get("disputes",()))
    valid = [p[0] for p in track["points"] if p[1] is not None and a-.10000001<=p[0]<=b+.10000001]
    broken = any(t-s>.35000001 for s,t in zip(valid,valid[1:]))
    return hits, conflict, broken


def assign(labels,tracks):
    result = []
    cost = np.zeros((len(labels),len(tracks)+len(labels)))
    for i,row in enumerate(labels):
        for j,tr in enumerate(tracks):
            hits,conflict,broken = overlap(tr,row)
            if min(hits)>=.30 and not conflict and not broken:
                cost[i,j] = len(labels)+1+min(hits)
    matches = dict(zip(*linear_sum_assignment(-cost)))
    for i,row in enumerate(labels):
        j = matches[i]
        good = cost[i,j]>0
        if not good and tracks:
            j = max(range(len(tracks)),key=lambda k:min(overlap(tracks[k],row)[0]))
        if not tracks:
            result.append(dict(linked=0, source=0., carry=0., reason="no track", track=""))
            continue
        tr = tracks[j]
        hits,conflict,broken = overlap(tr,row)
        reason = ("linked" if good else "missed source" if hits[0]<.30 else
                  "missed carry" if hits[1]<.30 else "disputed" if conflict else
                  "gap" if broken else "duplicate")
        result.append(dict(linked=int(good),source=hits[0],carry=hits[1],reason=reason,
                           track=tr["item_id"] if good else ""))
    return result


def score(source,out):
    if snapshot(source) != json.loads((out/"freeze.json").read_text()):
        raise ValueError("Frozen components changed")
    if {k:digest(out/(k+".json")) for k in CASES} != json.loads((out/"predictions.json").read_text()):
        raise ValueError("Predictions changed")
    rows = []
    for key in CASES:
        labels = list(csv.DictReader((ROOT/(key+"-items.csv")).read_text().splitlines()))
        detail = [dict(case=r["case"],file=key) for r in labels]
        for mode,folder in (("baseline",BASE),("auto",out)):
            tracks = json.loads((folder/(key+".json")).read_text())["tracks"]
            for row, result in zip(detail,assign(labels,tracks)):
                row.update({mode+"_"+k:v for k,v in result.items()})
        rows.extend(detail)
    if len(rows)!=23 or len({r["case"] for r in rows})!=23:
        raise ValueError("Expected all 23 item journeys")
    with (out/"links.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(total=len(rows), baseline=sum(r["baseline_linked"] for r in rows),
                   automatic=sum(r["auto_linked"] for r in rows), placement=None, staff=None,
                   status="NO-GO", research_only=True)
    write(out/"summary.json",summary)
    print(summary)


if __name__ == "__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
