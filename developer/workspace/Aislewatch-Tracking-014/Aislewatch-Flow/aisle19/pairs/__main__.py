"""Run on the two approved, retired histories only. No live cameras."""
from pathlib import Path
from threading import Event
import sys
import time
import platform
import cv2 as cv
import numpy as np
from aisle18 import nano
from aisle18.measure import verified, compute, output, STUDY, read
from aisle18.replay import (CASES, Surface, collisions, frames, inputs, memory,
                            digest, write, load)
from aisle18.verify import alignment, check
from . import __file__ as matching
from . import marks, weak_pairs, joint

PLAN = STUDY.parent/"pairs19"/"PROTOCOL.md"
CONTROL = STUDY/"compound"
ARMS = ("source", "joint")


def stamp():
    return dict(plan=digest(PLAN), source=digest(Path(matching)),
                caller=digest(Path(__file__)), tracker=digest(Path(nano.__file__)),
                prior=digest(CONTROL/"predictions.json"), weights=nano.PIN[2],
                checkpoint=digest(STUDY.parent/"007"/"research-hashes.txt"),
                cv=cv.__version__, np=np.__version__, python=platform.python_version())


def analyze(video, zones, events, end, params):
    start = time.perf_counter()
    observations = {}
    count = 0
    for t, im, period in frames(video, Event(), 10, 1800):
        if t < .5:
            continue
        if t >= end:
            break
        if abs(period-1/30) > 1e-6 or abs(t-.5-count/10) > 1e-5:
            raise ValueError("Incomplete frame series")
        if count == 0:
            base = im
            camera = Surface(im, [z["box"] for z in zones])
            pairs = list(weak_pairs(events, camera))
            selected = sorted({i for pair in pairs for i in pair})
        count += 1
        if any(-.2 <= t-events[i]["seconds"] <= 1.5 for i in selected):
            observations[round(t*10)] = marks(im, base, camera)
    if count != (end-.5)*10:
        raise ValueError("Missing samples")
    candidates = []
    for i,j in pairs:
        result = joint(events[i], events[j], observations, camera)
        if result is not None:
            candidates.append((result, i, j))
    seeds = {arm:[] for arm in ARMS}
    confirmed, used = [], set()
    for (quality, n, view, sources), i, j in sorted(candidates, key=lambda r:-r[0][0]):
        if {i, j} & used:
            continue
        used.update([i,j])
        confirmed.append(dict(pair=[i,j], quality=quality, co_presence=n/10))
        for idx, current, (_, src_time, src) in zip((i,j), view, sources):
            for arm, m, label in [("source",src_time,src), ("joint",n,current)]:
                e = events[idx]
                seeds[arm].append(dict(item_id=f"pair-{idx}", proposal=e["seconds"],
                    begin=max(0, m/10-4.5), proposal_end=e["end"], seed_time=m/10,
                    box=label.box(camera), temporal=False))
    tracks = {}
    for arm in ARMS:
        tracks[arm] = nano.replay(video, end, 10, params, seeds[arm])["tracks"] if seeds[arm] else []
    return dict(elapsed_s=time.perf_counter()-start, samples=count,
                source_sha256=digest(video), process_peak_bytes=memory(),
                pairs=pairs, weak_ids=selected, confirmed=confirmed, tracks=tracks,
                research_only=True, alerts=False, staff=None, placement=None)


def run(media, models, out):
    cv.setNumThreads(1)
    receipt = stamp()
    if receipt["checkpoint"] != "fe2ff386e3a2f6f1dbefb5b4726bed5f718164a66eb3787b364c1af70f63fd2e":
        raise ValueError("Missing reference")
    params = nano.config(models, 2)
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",receipt)
    for key,(end,_) in CASES.items():
        video,zones = inputs(media,key)
        r = analyze(video,zones,verified(CONTROL,key)["proposals"],end,params)
        write(out/(key+".json"),r)
        print(key,len(r["pairs"]),r["confirmed"],r["elapsed_s"],r["process_peak_bytes"],flush=True)
    nano.config(models,2)
    if receipt != stamp():
        raise ValueError("Changed research input")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder, key):
    if load(folder/"freeze.json") != stamp():
        raise ValueError("Stale research predictions")
    base = verified(CONTROL,key)
    data = verified(folder,key)
    if data["samples"] != (CASES[key][0]-.5)*10:
        raise ValueError("Dropped frames")
    rows = base["tracks"]
    times = [r["proposal"] for r in rows]
    loose = [base["proposals"][i]["seconds"] for i in data["weak_ids"]]
    yield "V18",collisions(rows),times
    yield "time_only",collisions(rows),times+loose
    ids = ["pair-"+str(i) for pair in data["confirmed"] for i in pair["pair"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicated motion hypothesis")
    for arm in ARMS:
        extra = data["tracks"][arm]
        if sorted(ids) != sorted(t["item_id"] for t in extra):
            raise ValueError("Dropped paired item")
        yield arm, collisions(rows+extra), times+[r["proposal"] for r in extra]


def aligned(folder, result):
    groups = {}
    for key in CASES:
        for tag, tracks, _ in variants(folder, key):
            groups.setdefault(tag,[]).append((key+".mp4",tracks))
    return {tag:alignment(result,tag,tracks) for tag,tracks in groups.items()}


def score(folder, result):
    output(result, compute(lambda k:variants(folder,k)))
    write(result/"aligned.json", aligned(folder,result))
    verify(folder,result)


def verify(folder, result):
    check(result,compute(lambda k:variants(folder,k)))
    table = aligned(folder,result)
    if load(result/"aligned.json") != table:
        raise ValueError("Mismatched same-window evidence")
    for tag,cases in table.items():
        print(tag,"same window",len(cases),"gained",sorted(set(cases)-set(table["V18"])),
              "lost",sorted(set(table["V18"])-set(cases)))
    print("NO-GO. Prior development inputs only.")


if __name__ == "__main__":
    {"run":run,"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
