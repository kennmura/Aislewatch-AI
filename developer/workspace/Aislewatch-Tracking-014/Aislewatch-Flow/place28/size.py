"""Print-size ablation for generated fixtures, with a physically unchanged product box."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import cv2 as cv
import json
import sys

from .controls import SAMPLES, tape, by_name, binding, W,H,condensed,fingerprint,draw
from . import inspect


def enlarged(case,fault,setting):
    for (t,img),p in zip(tape(case,fault),case.data["tracks"][0]["points"],strict=True):
        x,y=round(W*(p[1]+p[3])/2),round(H*(p[2]+p[4])/2)
        draw(img,25 if fault=="carry_swap" and round(10*t)==4 else 11,x,y,52)
        if setting=="turning":
            patch=img[y-45:y+45,x-45:x+45]
            patch[:]=cv.warpAffine(patch,cv.getRotationMatrix2D((44.5,44.5),120*t,1),
                                  (90,90),borderMode=cv.BORDER_REPLICATE)
        elif setting=="blur":
            img=cv.blur(img,(11,1))
        elif setting=="half":
            img=cv.resize(img,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
        yield t,img


def compare():
    start=perf_counter()
    cv.setNumThreads(1)
    scenarios=by_name()
    rows=[]
    summary={}
    for setting in ("native","half","blur","turning"):
        for name in SAMPLES:
            case=scenarios[name]
            for fault in ("clear","carry_swap"):
                raw=binding(case,enlarged(case,fault,setting))
                result=inspect(raw,case.zones,case.frames,enlarged(case,fault,setting),
                               source_sha256=raw["source_sha256"])
                flow=condensed(result)["a"]
                rows.append(dict(scenario=name,fault=fault,setting=setting,source=raw["source_sha256"],**flow))
        summary[setting]={f:sum(bool(x["events"]) for x in rows if x["setting"]==setting and x["fault"]==f)
                          for f in ("clear","carry_swap")}
    return dict(source=fingerprint(),module=sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows,
                generated=True,commercial_metrics=None,elapsed_s=perf_counter()-start,summary=summary)


if __name__=="__main__":
    out=compare()
    with Path(sys.argv[1]).open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False,indent=2)
    print(out["summary"])
