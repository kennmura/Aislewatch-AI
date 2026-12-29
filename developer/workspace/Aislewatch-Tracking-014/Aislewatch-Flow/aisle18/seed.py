"""Single-frame versus multi-frame patch selection. Identical past/future tracker."""
from collections import deque
from pathlib import Path
from threading import Event
import sys
import time
import numpy as np
import cv2 as cv
from edge.pilot_features import infer
from .locator import propose,SIDE,S
from .replay import (STUDY,SOURCE,CASES,Route,Surface,inputs,digest,frames,
                     load,memory,write,freeze)


def candidates(buf,e,front,base,trees):
    s = front.size
    x = round(e["x"]*(front.w-1))
    y = int(front.lip[x])
    if y<=0:
        return []
    size = round(SIDE*s/S)
    l,t = min(max(0,x-size//2),front.w-size),min(max(0,y-s),front.h-size)
    def patch(im):
        return cv.resize(im[t:t+size,l:l+size],(SIDE,SIDE),interpolation=cv.INTER_AREA)
    bg = patch(base)
    result = []
    for stamp,im in buf:
        if not -.2<=stamp-e["end"]<=.6:
            continue
        features,boxes = propose(patch(im),bg)
        u,v,d = boxes.T*size/SIDE
        dx,dy = (u+l-x)/s,(v+t-y)/s
        keep = (dy>=-.10)&(dy<2.2)&(np.abs(dx)<1.8)
        if not keep.any():
            continue
        logits = infer(trees,features[keep])[:,1]
        ids = np.flatnonzero(keep)
        score = logits-(.08*np.abs(dx[keep])+.08*np.abs(dy[keep]-.6)+.06*abs(stamp-e["end"]))
        for j in np.argsort(-score,kind="stable")[:6]:
            i = ids[j]
            a = int(round(d[i]))
            box = (int(min(front.w-a,max(0,round(l+u[i]-d[i]/2)))),
                   int(min(front.h-a,max(0,round(t+v[i]-d[i]/2)))),a,a)
            result.append((float(score[j]),stamp,im,box,float(logits[j])))
    return result


def choose(rows,s,multi):
    if not rows:
        return None
    def rank(a):
        value,t,_,(x,y,w,_),_ = a
        if not multi:
            return value
        support = {}
        for score,stamp,_,(l,k,d,_),p in rows:
            dt = abs(t-stamp)
            if .01<=dt<=.201:
                dist = np.hypot(x+w/2-l-d/2,y+w/2-k-d/2)
                affinity = p*np.exp(-.5*(dist/(s*(.35+4*dt)))**2)*min(w/d,d/w)
                support[stamp] = max(support.get(stamp,0.),affinity)
        return value+.6*sum(support.values())/4
    return max(rows,key=rank)


def replay(path,zones,events,end,weights):
    start = time.perf_counter()
    pending = deque(sorted(events,key=lambda e:e["end"]))
    buf = deque(maxlen=74)
    active = []
    tracks = {"single":[],"multi":[]}
    count = peak = 0
    missing = []
    for t,im,_ in frames(path,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-(.5+count/10))>1e-5:
            raise ValueError("Dropped frame")
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
        count += 1
        if count%10==0:
            peak = max(peak,memory() or 0)
        buf.append((t,im))
        active = [a for a in active if t<=a.end and a.track.missed<3]
        for a in active:
            a.step(t,im)
        while pending and t+1e-6>=pending[0]["end"]+.6:
            e = pending.popleft()
            rows = candidates(buf,e,front,base,weights["patch"])
            if not rows:
                missing.append(e["seconds"])
                continue
            same = {}
            for style in tracks:
                seed = choose(rows,front.size,style=="multi")
                key = (seed[1],seed[3])
                if key not in same:
                    route = Route(f"local-{len(tracks[style])+1}",e,seed[:4],buf,base)
                    route.row.update(temporal=e["temporal"],proposal_end=e["end"],
                                     confidence=seed[4],accepted=seed[4]>=float(weights["cutoff"]))
                    active.append(route)
                    same[key] = route.row
                tracks[style].append(same[key])
    missing.extend(e["seconds"] for e in pending)
    if count != (end-.5)*10 or len(tracks["single"])+len(missing)!=len(events):
        raise ValueError("Incomplete replay")
    for items in tracks.values():
        for row in items:
            row["points"].sort(key=lambda p:p[0])
    return dict(tracks=tracks,samples=count,no_seed=missing,process_peak_bytes=peak or None,
                source_sha256=digest(path),elapsed_s=time.perf_counter()-start,
                research_only=True,assisted=False,alerts=False)


def stamp(fit):
    return dict(seed=digest(Path(__file__)),generator=digest(Path(__file__).with_name("locator.py")),
                parent=freeze(),plan=digest(STUDY/"LOCATOR-PLAN.md"),fit=digest(fit/"fit.json"),
                weights=digest(fit/"weights.npz"))


def run(media,fit,out):
    cv.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    receipt = stamp(fit)
    if receipt["weights"]!=load(fit/"fit.json")["weights"]:
        raise ValueError("Wrong model")
    write(out/"freeze.json",receipt)
    with np.load(fit/"weights.npz",allow_pickle=False) as file:
        bank = dict(file)
    for name,(end,_) in CASES.items():
        path,zones = inputs(media,name)
        data = SOURCE/(name+".json")
        if digest(data)!=receipt["parent"]["proposals"][name]:
            raise ValueError("Proposal mismatch")
        result = replay(path,zones,load(data)["proposals"],end,bank)
        write(out/data.name,result)
        print(name,len(result["tracks"]["multi"]),len(result["no_seed"]),
              result["elapsed_s"],result["process_peak_bytes"],flush=True)
    if receipt!=stamp(fit):
        raise ValueError("Changed localizer")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
