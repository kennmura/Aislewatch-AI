"""D18 offline integration check. Never connects to cameras or emits notifications."""
from contextlib import ExitStack
from unittest.mock import patch
from threading import Event
from pathlib import Path
import sys,time
import cv2 as cv
from .crossing import flow
from . import nano,flowlink,repeat
from .replay import (STUDY,CASES,inputs,digest,load,write,frames,memory,collisions)
from .measure import verified,compute,output


def low_detail(*args):
    for t,im,dt in frames(*args):
        h,w = im.shape[:2]
        small = cv.resize(im,(w//2,h//2),interpolation=cv.INTER_AREA)
        yield t,cv.resize(small,(w,h),interpolation=cv.INTER_LINEAR),dt


def analyze(file,zones,end,params):
    """F18 motion, visual initialization, bidirectional tracks, D18 repeat checks."""
    start = time.perf_counter()
    proposals = flow.replay(file,zones,end,Event())["proposals"]
    selected = [e for e in proposals if e["temporal"]]
    seeds,missed = flowlink.localize(file,zones,selected,end)
    info = nano.replay(file,end,10,params,seeds)
    marks = repeat.flags(file,zones,end,info["tracks"])["marks"]
    decisions = [r["item_id"] for r in info["tracks"] if
                 not marks[r["item_id"]]["earlier"] and not marks[r["item_id"]]["carried_in"]]
    return dict(source_sha256=digest(file),proposals=proposals,tracks=info["tracks"],
                marks=marks,retained=decisions,no_seed=missed,research_only=True,
                staff=None,placement=None,alerts_enabled=False,commercial_release=False,
                elapsed_s=time.perf_counter()-start,peak_bytes=memory())


def stamp(method):
    return dict(condition=method,code=digest(Path(__file__)),model=nano.PIN[2],cv=cv.__version__,
        files={m.__name__:digest(Path(m.__file__)) for m in (flow,nano,flowlink,repeat)},
        original=flowlink.stamp(),plan=digest(STUDY/"REPRO-PLAN.md"))


def compare(name,data):
    old = verified(repeat.SOURCE,name)
    if (data["proposals"]!=verified(flowlink.PROPOSALS,name)["proposals"]
          or data["tracks"]!=old["tracks"] or data["no_seed"]!=old["no_seed"]
          or data["marks"]!=verified(STUDY/"repeats",name)["marks"]):
        raise ValueError("Original predictions not reproduced")


def run(media,weights,folder):
    cv.setNumThreads(1)
    if folder.name not in ("rerun","reduced"):
        raise ValueError("Unknown simulation")
    cfg = nano.config(weights,2)
    receipt = stamp(folder.name)
    folder.mkdir(exist_ok=False,parents=True)
    write(folder/"freeze.json",receipt)
    with ExitStack() as stack:
        if folder.name=="reduced":
            # Single-process test, inject identical resize on every decode pass.
            for module in (flow,flowlink,nano,repeat):
                stack.enter_context(patch.object(module,"frames",low_detail))
        for name,(end,_) in CASES.items():
            file,zones = inputs(media,name)
            data = analyze(file,zones,end,cfg)
            write(folder/(name+".json"),data)
            if folder.name=="rerun":
                compare(name,data)
            print(name,folder.name,len(data["retained"]),data["elapsed_s"],flush=True)
    nano.config(weights,2)
    if receipt!=stamp(folder.name):
        raise ValueError("Sources modified")
    write(folder/"predictions.json",{name:digest(folder/(name+".json")) for name in CASES})


def variants(folder,name):
    if stamp(folder.name)!=load(folder/"freeze.json"):
        raise ValueError("Changed inputs")
    d = verified(folder,name)
    if folder.name=="rerun":
        compare(name,d)
    rows = [r for r in d["tracks"] if r["item_id"] in d["retained"]]
    yield folder.name,collisions(rows),[r["proposal"] for r in rows]+d["no_seed"]


def score(folder,out):
    output(out,compute(lambda k:variants(folder,k)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
