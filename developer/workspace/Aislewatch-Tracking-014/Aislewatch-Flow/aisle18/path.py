"""Direction and carried-in controls on previously frozen V2 tracks."""
from collections import defaultdict
from pathlib import Path
import sys
import time
from threading import Event
import cv2 as cv
import numpy as np
from aisle16.follow import pixel, crop, signature, similarity
from .replay import (ROOT, CASES, STUDY, digest, frames, inputs, load, write,
                     Surface, collisions, memory)
from .measure import verified, compute, output

SOURCE = STUDY/"n2hz10"


def path_decision(path,appearance):
    """Time, signed shelf offset, crop index. No interpolated or occluded boxes."""
    entry,leave,returning = None,None,False
    for i,(t,z,k) in enumerate(path):
        if z<.5:
            continue
        for j in range(i-1,0,-1):
            if path[j][1]>.0 or path[j-1][1]>.0:
                continue
            if i+1>=len(path) or path[i+1][1]<.5:
                continue
            if max(z,path[i+1][1])-min(path[j][1],path[j-1][1])<1:
                continue
            if any(b[0]-a[0]>.35000001 for a,b in zip(path[j-1:i+1],path[j:i+2])):
                continue
            entry,leave = path[j][0],path[j+1][0]
            incoming = [key for _,offset,key in path[:j-1] if offset>=.5]
            matches = 0
            for key in incoming:
                h,a,c = similarity(appearance[key],appearance[k])
                matches += h>=.65 and a>=.55 and c>=.35
            returning = matches>=2
            break
        if entry is not None:
            break
    return dict(direction=entry is not None,arrival=entry,departure=leave,carried_in=returning)


def analyze(video,zones,tracks,end):
    tic = time.perf_counter()
    timeline = defaultdict(list)
    for i,tr in enumerate(tracks):
        for p in tr["points"]:
            if p[1] is not None and p[0]<=tr["proposal_end"]+1.2:
                timeline[round(p[0]*10)].append((i,p))
    crops,paths = {},defaultdict(list)
    count = 0
    for t,im,_ in frames(video,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-.5-count/10)>1e-5:
            raise ValueError("Incomplete sequence")
        if not count:
            front = Surface(im,[z["box"] for z in zones])
        count += 1
        for i,p in timeline.get(round(t*10),[]):
            x,y,w,h = pixel(p[1:5],im)
            lip = int(front.lip[min(front.w-1,x+w//2)])
            if lip<=0 or min(w,h)<4:
                continue
            key = i,round(t*10)
            crops[key] = signature(crop(im,(x,y,w,h)))
            paths[i].append((t,(y+.5*h-lip)/float(np.sqrt(w*h)),key))
    if count!=(end-.5)*10:
        raise ValueError("Missing frames")
    return dict(source_sha256=digest(video),samples=count,elapsed_s=time.perf_counter()-tic,
                peak_bytes=memory(),research_only=True,alerts=False,
                decisions={tr["item_id"]:path_decision(paths[i],crops) for i,tr in enumerate(tracks)})


def stamp():
    return dict(code=digest(Path(__file__)),source=digest(SOURCE/"predictions.json"),
                plan=digest(STUDY/"PATH-PLAN.md"),cv=cv.__version__)


def run(media,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    check = stamp()
    write(out/"freeze.json",check)
    for name,(end,_) in CASES.items():
        path,zones = inputs(media,name)
        result = analyze(path,zones,verified(SOURCE,name)["tracks"],end)
        write(out/(name+".json"),result)
        print(name,result["elapsed_s"],flush=True)
    if stamp()!=check:
        raise ValueError("Sources modified")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,name):
    if stamp()!=load(folder/"freeze.json"):
        raise ValueError("Source mismatch")
    rows = verified(SOURCE,name)["tracks"]
    decisions = verified(folder,name)["decisions"]
    if len(decisions)!=len(rows):
        raise ValueError("Missing path")
    for rule in ["out","veto","forest_veto"]:
        for timing in ["original","departure"]:
            tracks,times = [],[]
            for row in rows:
                d = decisions[row["item_id"]]
                if (d["direction"] and (rule=="out" or not d["carried_in"])
                        and (rule!="forest_veto" or row["temporal"])):
                    tracks.append(row)
                    times.append(row["proposal"] if timing=="original" else d["departure"])
            yield rule+"_"+timing,collisions(tracks),times


def score(folder,out):
    output(out,compute(lambda name:variants(folder,name)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
