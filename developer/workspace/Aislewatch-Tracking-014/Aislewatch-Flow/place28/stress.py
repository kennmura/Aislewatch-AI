"""Generated sensitivity analysis. No camera or video file input."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json
import sys

import cv2 as cv
import numpy as np
from .controls import SAMPLES, tape, by_name, binding, W,H,condensed,fingerprint
from . import inspect

SETTINGS=("native","quarter_turn","diagonal","turning","blur","three_quarters","half")


def altered(case,fault,setting):
    for (t,img),p in zip(tape(case,fault),case.data["tracks"][0]["points"],strict=True):
        if setting in ("quarter_turn","diagonal","turning"):
            x,y=round(W*(p[1]+p[3])/2),round(H*(p[2]+p[4])/2)
            angle={"quarter_turn":90.,"diagonal":45.,"turning":t*120.}[setting]
            patch=img[y-34:y+34,x-34:x+34]
            patch[:]=cv.warpAffine(patch,cv.getRotationMatrix2D((33.5,33.5),angle,1),
                                  (68,68),borderMode=cv.BORDER_REPLICATE)
        elif setting=="blur":
            img=cv.blur(img,(11,1))
        elif setting in ("three_quarters","half"):
            factor=.75 if setting=="three_quarters" else .5
            img=cv.resize(img,None,fx=factor,fy=factor,interpolation=cv.INTER_AREA)
        yield t,img


def run():
    start=perf_counter()
    cv.setNumThreads(1)
    scenarios=by_name()
    rows=[]
    summary={}
    for setting in SETTINGS:
        for name in SAMPLES:
            case=scenarios[name]
            for fault in ("clear","carry_swap"):
                raw=binding(case,altered(case,fault,setting))
                result=inspect(raw,case.zones,case.frames,altered(case,fault,setting),
                               source_sha256=raw["source_sha256"])
                flow=condensed(result)["a"]
                rows.append(dict(scenario=name,fault=fault,setting=setting,source=raw["source_sha256"],**flow))
        summary[setting]={f:sum(bool(x["events"]) for x in rows if x["setting"]==setting and x["fault"]==f)
                          for f in ("clear","carry_swap")}
    return dict(source=fingerprint(),module=sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows,
                generated=True,commercial_metrics=None,elapsed_s=perf_counter()-start,summary=summary)


if __name__=="__main__":
    out=run()
    with Path(sys.argv[1]).open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False,indent=2)
    print(out["summary"])
