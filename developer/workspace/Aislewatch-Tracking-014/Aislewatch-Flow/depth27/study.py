"""Reproducible, generated fixed-rig controls. Never read source footage."""
from dataclasses import replace
from pathlib import Path
import sys
import time
import cv2 as cv
import numpy as np
from aisle18.replay import RUNS,digest,write,load,memory
from aisle20.placement.fixtures import examples
from . import depth as d

HERE=RUNS/"depth27"
CORE=("same_shelf","different_shelf","moving_basket","moving_cart","return_regrasp",
      "remove_basket","remove_cart")
OPEN=("held_inside","bag_on_shelf","lost_hand_en_route","missing_coverage")
FAULTS=("clear","front","behind","edge","middle","desync","corner","competing",
        "hidden","unregistered","motion","identical_copy")


def cases():
    return {x.name:x for x in examples() if x.name in CORE+OPEN}


def prior(case):
    return d.original(*case.inputs(),source_sha256=case.data["source_sha256"])


def images(case,fault,start):
    if fault not in FAULTS+("withdraw_gap","second_failure","no_texture","bad_rig","reversed",
                            "one_view","stale","moving_depth","lost_after","swap"):
        raise ValueError("Unknown control")
    # Same signal for all fault variants of a single observation sequence.
    rng=np.random.default_rng(245830+len(case.frames))
    label=rng.integers(10,243,(32,40),np.uint8)
    other=rng.integers(10,243,(32,40),np.uint8)
    if fault=="no_texture":
        label[:]=135
    for tick,frame in enumerate(case.frames):
        a=np.full((d.H,d.W),48,np.uint8)
        b=np.full_like(a,68)
        obj=frame.products[0]
        x0,y0,x1,y1=obj.box
        x,y=round(d.W*(x0+x1)/2),round(d.H*(y0+y1)/2)
        texture=other if fault=="swap" and tick>=start else label
        a[y-16:y+16,x-20:x+20]=texture
        # Program the physical scene independently. Expose only pixels to the voter.
        disparity=80
        moving=case.name.startswith("moving_") and fault=="moving_depth"
        if moving and tick>=start-1:
            disparity+=2*(tick-start+1)
        if tick>=start-1:
            disparity={"front":97,"behind":64,"edge":76}.get(fault,disparity)
            if fault=="motion" and tick==start+2:
                disparity=83
            if fault=="second_failure" and tick>=20:
                disparity=64
        if fault=="middle" and tick==start+2:
            disparity=98
        right=x-disparity
        if not ((fault=="hidden" and tick==3) or (fault=="withdraw_gap" and tick==12)
                or (fault=="lost_after" and tick==len(case.frames)-1)):
            b[y-16:y+16,right-20:right+20]=texture
        if tick==start+2 and fault=="competing":
            b[y-16:y+16,right+30:right+70]=texture
        if tick==start+2 and fault=="corner":
            # Keep center coordinates unchanged. One patch disagrees by 4 pixels.
            b[y-14:y+1,right-20:right-4]=68
            b[y-11:y,right-13:right-2]=texture[5:16,3:14]
        zone=164/disparity if moving else 2.05
        volumes={z.id:(1.88,2.22) for z in case.zones if z.kind=="shelf"}
        for z in frame.mobile or ():
            volumes[z.id]=(zone-.17,zone+.17)
        if tick==start and fault=="unregistered":
            volumes={}
        pair=d.Pair(tick*100,tick*100,a,b,volumes)
        if fault=="desync" and tick==start:
            pair=replace(pair,stamp_b=tick*100+100)
        if fault=="bad_rig":
            pair=replace(pair,geometry="unreviewed")
        if fault=="one_view":
            pair=replace(pair,b=a)
        if fault=="reversed":
            pair=replace(pair,role=("right","left"))
        if fault=="stale" and tick==start:
            pair=replace(pair,stamp_a=0,stamp_b=0)
        yield pair


def reduce(result):
    if result["commercial_release"] is not False or result["alerts_enabled"] is not False or result["staff"] is not None:
        raise ValueError("Operational result")
    return dict(flows={k:dict(state=r["state"],events=r["events"],reason=r["reason"])
                       for k,r in result["flows"].items()},
                recovered=result["recovered"],removals=result["removals"])


def execute(case,fault):
    origin=prior(case)
    events=origin["flows"]["a"]["events"]
    first=round(10*events[0]["seconds"]) if events else 6
    return reduce(d.screen(case,images(case,fault,first)))


def measure():
    cv.setNumThreads(1)
    start=time.perf_counter()
    data={}
    for name,case in cases().items():
        variants=FAULTS if name in CORE else ("clear",)
        data[name]={"before":reduce(prior(case)),
                    "secondary":{fault:execute(case,fault) for fault in variants}}
    return dict(data=data,generated=True,release=False,code=digest(Path(d.__file__)),
        fixture=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),cv=cv.__version__,
        numpy=np.__version__,elapsed_s=time.perf_counter()-start,peak_bytes=memory())


def assess(result):
    if (result["generated"] is not True or result["release"] is not False or
          result["code"]!=digest(Path(d.__file__)) or result["fixture"]!=digest(Path(__file__)) or
          result["plan"]!=digest(HERE/"PLAN.md") or set(result["data"])!=set(CORE+OPEN)):
        raise ValueError("Invalid record")
    counts=dict(clean=0,controls=0,negative=0,original_closures=0,unsupported=0,copy=0)
    for name,row in result["data"].items():
        before=row["before"]
        if set(row["secondary"])!=set(FAULTS if name in CORE else ("clear",)):
            raise ValueError("Missing cases")
        for key,after in row["secondary"].items():
            decision=after["flows"]["a"]
            if name in OPEN:
                counts["controls"]+=int(not decision["events"] and decision["state"]=="open")
            elif key=="clear":
                counts["clean"]+=int(before==after)
            elif key=="identical_copy":
                counts["copy"]+=int(before==after and bool(decision["events"]))
            else:
                counts["negative"]+=1
                counts["original_closures"]+=int(bool(before["flows"]["a"]["events"]))
                counts["unsupported"]+=int(bool(after["removals"] or after["recovered"] or any(
                    r["events"] or r["state"]!="open" for r in after["flows"].values())))
    return counts


if __name__=="__main__":
    path=HERE/"trial.json"
    if sys.argv[1:]==["--verify"]:
        observed=load(path)
        repeated=measure()
        if observed["data"]!=repeated["data"]:
            raise ValueError("Numerical mismatch")
    elif not sys.argv[1:]:
        if path.exists():
            raise ValueError("Existing result")
        observed=measure()
        write(path,observed)
    else:
        raise ValueError("No input accepted")
    print(assess(observed),observed["elapsed_s"],observed["peak_bytes"])
