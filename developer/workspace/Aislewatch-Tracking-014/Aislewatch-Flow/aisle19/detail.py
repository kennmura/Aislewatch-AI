"""Compare loss of spatial detail using the same source pixels and frozen detector."""
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from unittest.mock import patch
import sys,time
import numpy as np
import cv2 as cv
from aisle18 import measure as m,nano,repeat,flowlink,compound
from aisle18.crossing import flow
from aisle18.replay import RUNS,STUDY,CASES,inputs,frames,write,load,digest,memory
from . import full,shape,quality,joint,track
from .pairs import body

HERE = RUNS/"detail19"
STYLES = ("native","linear","cubic","lanczos","direct")


def transform(im,method):
    if method=="native":
        return im
    h,w = im.shape[:2]
    small = cv.resize(im,(w//2,h//2),interpolation=cv.INTER_AREA)
    if method=="direct":
        return small
    kernel = dict(linear=cv.INTER_LINEAR,cubic=cv.INTER_CUBIC,lanczos=cv.INTER_LANCZOS4)
    return cv.resize(small,(w,h),interpolation=kernel[method])


def direct(*args):
    for t,im,dt in frames(*args):
        yield t,transform(im,"direct"),dt


def stamp():
    return dict(plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),flow=flow.freeze(),
                base=full.inventory(shape.STUDY/"fit2",quality.STUDY/"fit","native"),
                styles=list(STYLES))


def proposals(path,zones,end):
    models = {}
    elapsed = dict.fromkeys(STYLES,0.)
    count = 0
    for t,im,dt in frames(path,Event(),30,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if round((t-.5)*30)%2:
            continue
        if abs(t-.5-count/15)>1e-5 or abs(dt-1/30)>1e-6:
            raise ValueError("Discontinuous clock")
        for method in STYLES:
            start = time.perf_counter()
            data = transform(im,method)
            if not count:
                models[method] = flow.Flow(data,[z["box"] for z in zones])
            models[method].step(t,data)
            elapsed[method]+=time.perf_counter()-start
        count+=1
    if count!=(end-.5)*15+.5:
        raise ValueError("Missing samples")
    return dict(samples=count,elapsed_s=elapsed,source_sha256=digest(path),peak_bytes=memory(),
            research_only=True,proposals={name:model.events() for name,model in models.items()})


def analyze(media,out):
    cv.setNumThreads(1)
    before = stamp()
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",before)
    for k,(end,_) in CASES.items():
        result = proposals(*inputs(media,k),end)
        write(out/(k+".json"),result)
        print(k,result["samples"],result["elapsed_s"],flush=True)
    if before!=stamp():
        raise ValueError("Changed inputs")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def run(media,models,out):
    shape.setup()
    before = stamp()
    fit,policy = shape.STUDY/"fit2",quality.STUDY/"fit"
    if load(policy/"freeze.json")!=quality.stamp(fit):
        raise ValueError("Training receipt mismatch")
    for n,h in load(policy/"manifest.json")["sha256"].items():
        if digest(policy/n)!=h:
            raise ValueError("Model mismatch")
    if digest(STUDY/"fit"/"weights.npz")!="cf5c0539184e575a2a66d1cf6c003db1c3ff99402f7a65a9f40bb7ddcb413a0e":
        raise ValueError("Localizer mismatch")
    params = nano.config(models,2)
    net,_,_ = shape.restore(fit)
    with np.load(STUDY/"fit"/"weights.npz",allow_pickle=False) as z:
        trees = z["patch"]
    with np.load(policy/"policy.npz",allow_pickle=False) as f:
        forest = dict(f)
    cut = load(policy/"operating.json")["cut"]
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",before)
    with ExitStack() as stack:
        for module in (flow,flowlink,nano,repeat,compound,body,joint,track):
            stack.enter_context(patch.object(module,"frames",direct))
        for k,(end,_) in CASES.items():
            path,zones = inputs(media,k)
            data = full.analyze(path,zones,end,params,trees,net,forest,cut)
            write(out/(k+".json"),data)
            print(k,len(data["tracks"]),data["elapsed_s"],data["peak_bytes"],flush=True)
    if before!=stamp():
        raise ValueError("Study changed")
    nano.config(models,2)
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    {"flow":analyze,"direct":run}[sys.argv[1]](*map(Path,sys.argv[2:]))
