"""Test a secondary offline weak-pair proposal only where V18 has no nearby strong claim."""
from collections import deque
from pathlib import Path
from threading import Event
import time,sys
import cv2 as cv
import numpy as np
from aisle16.follow import xyxy
from aisle18 import seed, nano
from aisle18.replay import (CASES, Surface, collisions, frames, inputs, memory, STUDY,
                            digest, write, load, locate)
from aisle18.measure import verified, compute, output
from aisle18.verify import alignment,check
from . import body

HERE = body.HERE
BASE = body.print_cue.CONTROL
MODEL = STUDY/"fit"/"weights.npz"
ARMS = ("forest","foreground","lip")


def isolated(a,b,accepted,camera):
    return not any(abs(r["seconds"]-e["seconds"]) <= 4.5 and
        abs(r["x"]-e["x"])*(camera.w-1) <= 2.5*camera.size
        for r in accepted for e in (a,b))


def lipseed(buf,e,camera,base):
    x = round(e["x"]*(camera.w-1))
    y = int(camera.lip[x])
    s = camera.size
    options = []
    for t,im in buf:
        if not -.2 <= t-e["seconds"] <= .6:
            continue
        for mark in body.components(im,base,camera):
            if abs(mark.x-x) <= s:
                dist = np.hypot(mark.x-x,mark.y-y)/s + abs(t-e["seconds"])
                options.append((dist,t,mark.box(camera)))
    return min(options,key=lambda r:r[0]) if options else None


def analyze(video,zones,key,end,params,trees):
    start = time.perf_counter()
    base = verified(BASE,key)
    proposals = base["proposals"]
    times = {r["proposal"] for r in base["tracks"]}
    accepted = [r for r in proposals if r["seconds"] in times]
    hypotheses = verified(HERE/"body",key)["confirmed"]
    count = 0
    buf = deque(maxlen=12)
    seeds = []
    missing = {tag:[] for tag in ARMS}
    for t,im,period in frames(video,Event(),10,1800):
        if t < .5:
            continue
        if t >= end:
            break
        if abs(period-1/30)>1e-6 or abs(t-.5-count/10)>1e-5:
            raise ValueError("Missing frame")
        if not count:
            bg = im
            camera = Surface(bg,[z["box"] for z in zones])
            pairs = [r["pair"] for r in hypotheses if isolated(
                *(proposals[i] for i in r["pair"]),accepted,camera)]
            ids = sorted(i for p in pairs for i in p)
            pending = deque(ids)
        count += 1
        buf.append((t,im))
        while pending and t+1e-6 >= proposals[pending[0]]["end"]+.6:
            idx = pending.popleft()
            e = proposals[idx]
            forest = seed.choose(seed.candidates(buf,e,camera,bg,trees), camera.size,False)
            contrast = locate(buf,e,camera,bg)
            nearest = lipseed(buf,e,camera,bg)
            for tag,row in zip(ARMS,[forest,contrast,nearest]):
                if row is None:
                    missing[tag].append(idx)
                    continue
                when = row[1]
                box = row[2] if tag=="lip" else xyxy(row[3],row[2])
                seeds.append(dict(item_id=f"{tag}-{idx}",proposal=e["seconds"],variant=tag,
                    begin=max(0,when-4.5),proposal_end=e["end"],seed_time=when,box=box,temporal=False))
    if count!=(end-.5)*10 or pending:
        raise ValueError("Incomplete replay")
    tracks = nano.replay(video,end,10,params,seeds)["tracks"] if seeds else []
    return dict(elapsed_s=time.perf_counter()-start, samples=count, source_sha256=digest(video),
                process_peak_bytes=memory(), pairs=pairs, no_seed=missing, tracks=tracks,
                research_only=True,alerts=False,staff=None,placement=None)


def stamp():
    return dict(parent=body.stamp(),prior=digest(HERE/"body"/"predictions.json"),
                plan=digest(HERE/"ISOLATED-PLAN.md"),code=digest(Path(__file__)),
                forest=digest(MODEL),selector=digest(Path(seed.__file__)))


def run(media,models,out):
    cv.setNumThreads(1)
    params = nano.config(models,2)
    receipt = stamp()
    if (receipt["parent"] != load(HERE/"body"/"freeze.json")
        or receipt["forest"] != load(BASE/"freeze.json")["forest"]):
        raise ValueError("Changed controls")
    with np.load(MODEL,allow_pickle=False) as fp:
        trees = fp["patch"]
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for key,(end,_) in CASES.items():
        video,zones = inputs(media,key)
        data = analyze(video,zones,key,end,params,trees)
        write(out/(key+".json"),data)
        print(key,data["pairs"],data["no_seed"],data["elapsed_s"],data["process_peak_bytes"],flush=True)
    nano.config(models,2)
    if receipt != stamp():
        raise ValueError("Changed inputs")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def additions(folder,key):
    if load(folder/"freeze.json") != stamp():
        raise ValueError("Changed controls")
    data = verified(folder,key)
    base = verified(BASE,key)
    ids = sorted(i for pair in data["pairs"] for i in pair)
    original = verified(HERE/"body",key)
    times = [base["proposals"][i]["seconds"] for i in ids]
    for tag in ("isolated",*ARMS):
        if tag=="isolated":
            extra = [r for r in original["tracks"]["body_source"]
                     if r["item_id"] in {f"body-{i}" for i in ids}]
            missing = []
        else:
            extra = [r for r in data["tracks"] if r["variant"]==tag]
            missing = data["no_seed"][tag]
        if sorted([r["proposal"] for r in extra]+[base["proposals"][i]["seconds"]
                  for i in missing]) != sorted(times):
            raise ValueError("Missing proposals")
        yield tag,extra,times


def variants(folder,key):
    yield from body.variants(HERE/"body",key)
    base = verified(BASE,key)["tracks"]
    for tag,extra,times in additions(folder,key):
        yield tag,collisions(base+extra),[r["proposal"] for r in base]+times


def aligned(folder,result):
    groups = {}
    for key in CASES:
        for tag,rows,_ in variants(folder,key):
            groups.setdefault(tag,[]).append((key+".mp4",rows))
    return {tag:alignment(result,tag,rows) for tag,rows in groups.items()}


def score(folder,result):
    output(result,compute(lambda k:variants(folder,k)))
    write(result/"aligned.json",aligned(folder,result))
    verify(folder,result)


def verify(folder,result):
    check(result,compute(lambda k:variants(folder,k)))
    table = aligned(folder,result)
    if load(result/"aligned.json") != table:
        raise ValueError("Changed alignment")
    for tag,cases in table.items():
        print(tag,"same window",len(cases),"gained",sorted(set(cases)-set(table["V18"])),
              "lost",sorted(set(table["V18"])-set(cases)))
    print("NO-GO. No qualification or release.")


if __name__=="__main__":
    {"run":run,"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
