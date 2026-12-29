"""D18. Keep competing hypotheses separate. No relabeling or inferred releases."""
import sys,time
from pathlib import Path
from collections import defaultdict
from threading import Event
import cv2 as cv
import numpy as np
from aisle16.follow import pixel,crop,signature,similarity,iou
from aisle16.history import as_size
from .replay import STUDY,CASES,digest,write,load,frames,inputs,Surface,collisions,memory
from .measure import verified,compute,output

SOURCE = STUDY/"flowlink"


def continues(previous,row):
    # Require three observations in five 10 Hz samples around the seed.
    def select(tr):
        return {round(p[0]*10):as_size(p[1:5]) for p in tr["points"]
                if p[1] is not None and abs(p[0]-row["seed_time"])<=.20000001}
    a,b = select(previous),select(row)
    hits = {n for n in a.keys() & b.keys() if iou(a[n],b[n])>=.30}
    return any(n+1 in hits and n+2 in hits for n in hits)


def already_held(observations,t,seed):
    indices = set()
    for n,(z,appearance) in observations.items():
        if n/10>=t-.1 or z<.50:
            continue
        h,a,c = similarity(appearance,seed)
        if h>=.65 and a>=.55 and c>=.35:
            indices.add(n)
    return any(n+1 in indices and n+2 in indices for n in indices)


def flags(video,zones,end,tracks):
    start = time.perf_counter()
    table = defaultdict(list)
    evidence = defaultdict(dict)
    for tr in tracks:
        for p in tr["points"]:
            if p[1] is not None and p[0]<=max(tr["proposal"],tr["seed_time"]):
                table[round(10*p[0])].append((tr["item_id"],p))
    count = 0
    for t,im,_ in frames(video,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-(.5+count/10))>1e-5:
            raise ValueError("Dropped interval")
        if not count:
            front = Surface(im,[z["box"] for z in zones])
        count+=1
        n = round(t*10)
        for key,p in table[n]:
            x,y,w,h = b = pixel(p[1:5],im)
            lip = front.lip[min(front.w-1,x+w//2)]
            gap = (y+h*.5-lip)/np.sqrt(w*h) if lip else -1
            evidence[key][n] = (gap,signature(crop(im,b)))
    if count!=(end-.5)*10:
        raise ValueError("Incomplete sample")
    marks = {}
    tracks = sorted(tracks,key=lambda t:t["proposal"])
    for i,tr in enumerate(tracks):
        key = tr["item_id"]
        prev = [p["item_id"] for p in tracks[:i] if continues(p,tr)]
        obs = evidence[key]
        seed = obs[round(tr["seed_time"]*10)][1]
        marks[key] = dict(earlier=prev,conflict=len(prev)>1,
                          carried_in=already_held(obs,tr["proposal"],seed))
    return dict(marks=marks,samples=count,source_sha256=digest(video),research_only=True,
                staff=None,placement=None,elapsed_s=time.perf_counter()-start,peak_bytes=memory())


def stamp():
    return dict(source=digest(SOURCE/"predictions.json"),code=digest(Path(__file__)),
                plan=digest(STUDY/"REPEAT-PLAN.md"))


def run(media,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    check = stamp()
    write(out/"freeze.json",check)
    for name,(end,_) in CASES.items():
        p,z = inputs(media,name)
        data = flags(p,z,end,verified(SOURCE,name)["tracks"])
        write(out/(name+".json"),data)
        print(name,data["elapsed_s"],flush=True)
    if stamp()!=check:
        raise ValueError("Changed files")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,name):
    if load(folder/"freeze.json")!=stamp():
        raise ValueError("Changes to study")
    data = verified(SOURCE,name)
    marks = verified(folder,name)["marks"]
    for tag in ("overlap","incoming","both"):
        keep = []
        for tr in data["tracks"]:
            r = marks[tr["item_id"]]
            if (tag!="incoming" and r["earlier"]) or (tag!="overlap" and r["carried_in"]):
                continue
            keep.append(tr)
        yield "repeat_"+tag,collisions(keep),[t["proposal"] for t in keep]+data["no_seed"]


def score(folder,out):
    output(out,compute(lambda k:variants(folder,k)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
