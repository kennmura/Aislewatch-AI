"""Re-run H19 on the Q19 geometry. Without measured contact, never infer release."""
from pathlib import Path
import sys
from threading import Event
import cv2 as cv
from aisle18 import measure as m
from aisle18.replay import RUNS,CASES,digest,load,write,inputs
from . import hands,support,shape,quality,joint

STUDY = hands.STUDY


def routes(k):
    g = quality.STUDY
    data = support.variants(k,shape.STUDY/"fit2",g/"fit",joint.STORAGE/"raw",
                            g/"inference",support.STUDY/"pred")
    return next(row for row in data if row[0]=="path_vote")


def stamp():
    return dict(hand=hands.stamp(joint.STORAGE/"raw"),code=digest(Path(__file__)),
                plan=digest(STUDY/"Q19-PLAN.md"),
                packets=digest(support.STUDY/"pred"/"predictions.json"))


def run(media,models,out):
    cv.setNumThreads(1)
    receipt = stamp()
    detector = hands.Detector(models)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for k,(end,_) in CASES.items():
        file,_ = inputs(media,k)
        _,rows,_ = routes(k)
        data = hands.analyze(detector,file,end,rows,Event())
        def inventory(info):
            return [(key,t,wide=="unknown",observed=="disputed")
                    for key,t,wide,near,observed in info["evidence"]]
        if inventory(m.verified(STUDY/"pred",k))!=inventory(data):
            raise ValueError("Different full-frame visibility, observations or disputes")
        write(out/(k+".json"),data)
        print(k,data["counts"],data["elapsed_s"],data["peak_bytes"],flush=True)
    hands.verify_models(models)
    if stamp()!=receipt:
        raise ValueError("Study drift")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
