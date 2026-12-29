"""P19 chromatic body components. Strictly offline paired-proposal study."""
from pathlib import Path
from threading import Event
import sys
import time
import cv2 as cv
import numpy as np
from aisle18 import nano
from aisle18.measure import verified, compute, output
from aisle18.replay import (CASES, Surface, collisions, frames, inputs, memory,
                            digest, write, load)
from aisle18.verify import alignment, check
from . import Mark, weak_pairs, joint
from . import __main__ as print_cue

HERE = print_cue.PLAN.parent
ARMS = ("body_source", "body_joint")


def components(image, base, camera):
    """Group contiguous, compact coloured surfaces. No printed-label gate."""
    s = camera.size
    lo = max(0, int(camera.lip[camera.lip > 0].min()) - s)
    hi = min(camera.h, int(camera.lip.max()) + 4*s)
    p = image[lo:hi]
    diff = cv.GaussianBlur(cv.absdiff(p, base[lo:hi]), (5, 5), 0).max(2)
    hsv = cv.cvtColor(p, cv.COLOR_BGR2HSV)
    strong = (diff > 32) & (hsv[:, :, 1] > 132) & (np.ptp(p,2) > 45)
    v,u = np.nonzero(strong)
    hue = hsv[v,u,0].astype(float)
    candidates = []
    for peak in range(0,180,15):
        keep = np.abs((hue-peak+90) % 180 - 90) <= 15
        if keep.sum() < .04*s*s:
            continue
        mask = np.zeros_like(strong,dtype=np.uint8)
        mask[v[keep],u[keep]] = 1
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3,3),np.uint8))
        _,labels,stats,centers = cv.connectedComponentsWithStats(mask)
        for i,((_,_,w,h,count),(x,y)) in enumerate(zip(stats[1:],centers[1:]),1):
            lip = camera.lip[round(x)]
            if (not lip or y+lo < lip-.25*s or y+lo > lip+2.5*s
                or count < .04*s*s or max(w,h) > s):
                continue
            inside = keep & (labels[v,u]==i)
            if inside.sum() < .04*s*s:
                continue
            z = np.mean(np.exp((1j*np.pi/90)*hue[inside]))
            tone = float((np.angle(z)*90/np.pi) % 180)
            candidates.append(Mark(float(x),float(y+lo),tone,float(inside.sum()/(s*s))))
    return sorted(set(candidates), key=lambda m:(-m.mass, m.x, m.y, m.hue))[:32]


def analyze(video,zones,events,end,params):
    start = time.perf_counter()
    observations = {}
    count = 0
    for t,im,period in frames(video,Event(),10,1800):
        if t < .5:
            continue
        if t >= end:
            break
        if abs(period-1/30) > 1e-6 or abs(t-.5-count/10) > 1e-5:
            raise ValueError("Incomplete frame series")
        if not count:
            base = im
            front = Surface(im,[z["box"] for z in zones])
            pairs = list(weak_pairs(events,front))
            indices = sorted({i for pair in pairs for i in pair})
        if any(-.2 <= t-events[i]["seconds"] <= 1.5 for i in indices):
            observations[round(t*10)] = components(im,base,front)
        count += 1
    if count != (end-.5)*10:
        raise ValueError("Missing samples")
    candidates = []
    for i,j in pairs:
        match = joint(events[i],events[j],observations,front)
        if match is not None:
            candidates.append((match,i,j))
    seeds = {tag:[] for tag in ARMS}
    used = set()
    selected = []
    for (quality,n,view,sources),i,j in sorted(candidates,key=lambda r:-r[0][0]):
        if {i,j} & used:
            continue
        used.update([i,j])
        selected.append(dict(pair=[i,j],co_presence=n/10,quality=quality))
        for idx,mark,(_,m,src) in zip((i,j),view,sources):
            e = events[idx]
            for arm,k,label in [(ARMS[0],m,src),(ARMS[1],n,mark)]:
                seeds[arm].append(dict(item_id=f"body-{idx}",proposal=e["seconds"],
                    begin=max(0,k/10-4.5),proposal_end=e["end"],seed_time=k/10,
                    box=label.box(front),temporal=False))
    tracks = {tag:nano.replay(video,end,10,params,init)["tracks"] if init else []
              for tag,init in seeds.items()}
    return dict(elapsed_s=time.perf_counter()-start, samples=count, source_sha256=digest(video),
                process_peak_bytes=memory(), pairs=pairs, confirmed=selected, tracks=tracks,
                research_only=True, alerts=False, staff=None, placement=None)


def stamp():
    return dict(parent=print_cue.stamp(),prior=digest(HERE/"pred"/"predictions.json"),
                plan=digest(HERE/"BODY-PLAN.md"),code=digest(Path(__file__)))


def run(media,models,out):
    cv.setNumThreads(1)
    params = nano.config(models,2)
    receipt = stamp()
    if receipt["parent"] != load(HERE/"pred"/"freeze.json"):
        raise ValueError("Changed comparison")
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",receipt)
    for key,(end,_) in CASES.items():
        video,zones = inputs(media,key)
        r = analyze(video,zones,verified(print_cue.CONTROL,key)["proposals"],end,params)
        write(out/(key+".json"),r)
        print(key,len(r["pairs"]),r["confirmed"],r["elapsed_s"],r["process_peak_bytes"],flush=True)
    nano.config(models,2)
    if receipt != stamp():
        raise ValueError("Changed files")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,key):
    if load(folder/"freeze.json") != stamp():
        raise ValueError("Stale prediction")
    yield from print_cue.variants(HERE/"pred",key)
    base = verified(print_cue.CONTROL,key)
    data = verified(folder,key)
    if data["pairs"] != verified(HERE/"pred",key)["pairs"] or data["samples"] != (CASES[key][0]-.5)*10:
        raise ValueError("Different hypotheses")
    expected = {f"body-{i}":base["proposals"][i]["seconds"]
                for pair in data["confirmed"] for i in pair["pair"]}
    for arm in ARMS:
        extra = data["tracks"][arm]
        if (len(expected) != len(extra) or len(extra) != 2*len(data["confirmed"])
            or {t["item_id"]:t["proposal"] for t in extra} != expected):
            raise ValueError("Incomplete result")
        rows = base["tracks"]+extra
        yield arm,collisions(rows),[r["proposal"] for r in rows]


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


if __name__ == "__main__":
    {"run":run,"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
