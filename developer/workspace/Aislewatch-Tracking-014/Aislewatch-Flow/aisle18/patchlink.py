"""Pure ablation of trained foreground seeding on F18. Local research only."""
from pathlib import Path
from collections import deque
from threading import Event
import time,sys
import cv2 as cv
import numpy as np
from aisle16.follow import xyxy
from . import nano,extend,seed
from .flowlink import PROPOSALS
from .replay import STUDY,CASES,digest,write,load,frames,inputs,Surface,collisions
from .measure import verified,compute,output


def select(video,zones,end,key,weights):
    proposals = sorted([e for e in verified(PROPOSALS,key)["proposals"] if e["temporal"]],
                       key=lambda e:e["end"])
    original = verified(extend.BASE,key)["tracks"]
    if len(original)!=len(proposals):
        raise ValueError("Missing baseline seed")
    todo = deque(proposals)
    buf = deque(maxlen=12)
    kept,skips = [],[]
    count = 0
    for t,im,_ in frames(video,Event(),10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if abs(t-(.5+count/10))>1e-5:
            raise ValueError("Frame discontinuity")
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
        count+=1
        buf.append((t,im))
        while todo and t+1e-6>=todo[0]["end"]+.6:
            event = todo.popleft()
            ref, = [r for r in original if r["proposal"]==event["seconds"] and r["begin"]==event["begin"]]
            rows = seed.candidates(buf,event,front,base,weights)
            if not rows:
                skips.append(dict(item_id=ref["item_id"],proposal=event["seconds"]))
                continue
            score,when,image,b,confidence = seed.choose(rows,front.size,False)
            kept.append(dict(item_id=ref["item_id"],proposal=event["seconds"],begin=max(0,when-4.5),
                       proposal_end=event["end"],seed_time=when,box=xyxy(b,image),temporal=True,
                       image_score=score,confidence=confidence))
    if todo or count!=(end-.5)*10:
        raise ValueError("Incomplete input")
    return kept,skips


def stamp():
    return dict(code=digest(Path(__file__)),locator=seed.stamp(STUDY/"fit"),parent=extend.stamp("history"),
                plan=digest(STUDY/"PATCH-LINK-PLAN.md"))


def run(media,models,out):
    cv.setNumThreads(1)
    params = nano.config(models,2)
    receipt = stamp()
    fit = STUDY/"fit"
    if digest(fit/"weights.npz")!=load(fit/"fit.json")["weights"]:
        raise ValueError("Unrecognized forest")
    with np.load(fit/"weights.npz",allow_pickle=False) as z:
        trees = z["patch"]
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",receipt)
    for name,(end,_) in CASES.items():
        start = time.perf_counter()
        video,zones = inputs(media,name)
        selected,missed = select(video,zones,end,name,trees)
        data = nano.replay(video,end,10,params,selected)
        data.update(total_s=time.perf_counter()-start,missing=missed)
        write(out/(name+".json"),data)
        print(name,len(selected),len(missed),data["total_s"],flush=True)
    nano.config(models,2)
    if stamp()!=receipt:
        raise ValueError("Source changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,name):
    if stamp()!=load(folder/"freeze.json"):
        raise ValueError("Fingerprint mismatch")
    data = verified(folder,name)
    marks = verified(extend.FILTER,name)["marks"]
    if {r["item_id"] for r in data["tracks"]+data["missing"]}!=set(marks):
        raise ValueError("Missing proposals")
    for tag in ("all","overlap","both"):
        def keep(row):
            d = marks[row["item_id"]]
            return tag=="all" or (not d["earlier"] and (tag=="overlap" or not d["carried_in"]))
        tracks = [r for r in data["tracks"] if keep(r)]
        yield "patch_"+tag,collisions(tracks),[r["proposal"] for r in tracks+list(filter(keep,data["missing"]))]


def score(folder,out):
    output(out,compute(lambda name:variants(folder,name)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
