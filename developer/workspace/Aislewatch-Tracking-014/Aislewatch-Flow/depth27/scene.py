"""Generated background references and whole-image displacements only."""
from dataclasses import replace
import numpy as np
import cv2 as cv
from . import study as s,depth as d

HERE=s.RUNS/"rig27"
ANCHORS=((90,67),(478,54),(835,86),(107,465),(476,481),(860,456))
CLEAN=("unchanged","up","down","jpeg")
UNSAFE=("left_shift","right_shift","behind_shift","partial","hidden","duplicate",
        "drift","over_limit","front","behind","missing_product","same_view")
LOCAL="local_only"
MODES=CLEAN+UNSAFE+(LOCAL,)


def background():
    rng=np.random.default_rng(234545)
    pair=[]
    for channel in range(2):
        image=np.zeros((d.H,d.W),np.uint8)
        for x,y in ANCHORS:
            image[y-10:y+11,x-10:x+11]=rng.integers(25,225,(21,21),dtype=np.uint8)
        image.flags.writeable=False
        pair.append(image)
    return tuple(pair)


def paint(im,ref):
    for x,y in ANCHORS:
        im[y-10:y+11,x-10:x+11]=ref[y-10:y+11,x-10:x+11]


def shift(im,dx,dy):
    return cv.warpAffine(im,np.array([[1.,0.,dx],[0.,1.,dy]]),(d.W,d.H),flags=cv.INTER_NEAREST)


def jpeg(im):
    ok,b=cv.imencode(".jpg",im,[cv.IMWRITE_JPEG_QUALITY,78])
    if not ok:
        raise ValueError("Generated image")
    return cv.imdecode(b,cv.IMREAD_GRAYSCALE)


def generate(case,name):
    if name not in MODES:
        raise ValueError("Unsupported study")
    first=round(10*s.prior(case)["flows"]["a"]["events"][0]["seconds"])
    fault={"right_shift":"front","left_shift":"front","behind_shift":"behind","local_only":"front",
           "missing_product":"hidden","front":"front","behind":"behind"}.get(name,"clear")
    left,right=background()
    for t,f in enumerate(s.images(case,fault,first)):
        a,b=f.a,f.b
        if name==LOCAL and t>=first-1:
            b=shift(b,17,0)
        paint(a,left)
        paint(b,right)
        if name=="up":
            b=shift(b,0,-1)
        if name=="down":
            b=shift(b,0,1)
        if name=="over_limit":
            b=shift(b,0,2)
        if name=="right_shift":
            b=shift(b,17,0)
        if name=="behind_shift":
            b=shift(b,-16,0)
        if name=="left_shift":
            a=shift(a,-17,0)
        if name=="jpeg":
            a,b=jpeg(a),jpeg(b)
        if name=="same_view":
            b=a
        if name=="partial" and t==first+2:
            b=shift(b,1,0)
        if name=="hidden" and t==first+2:
            b[:100]=0
        if name=="duplicate" and t==first+2:
            b[57:78,102:123]=b[57:78,80:101]
        if name=="drift" and t==first+2:
            b[:100]=shift(b,0,1)[:100]
        yield replace(f,a=a,b=b)


def run(sample):
    cases=s.cases()
    results={}
    for name in s.CORE:
        case=cases[name]
        rows={}
        for mode in MODES:
            rows[mode]=s.reduce(d.screen(case,sample(case,mode)))
        results[name]=rows
    return results


def counts(out):
    return {m:sum(bool(out[k][m]["flows"]["a"]["events"]) for k in s.CORE) for m in MODES}


if __name__=="__main__":
    from sys import argv
    if len(argv)!=1 or (HERE/"before.json").exists():
        raise ValueError("Generated comparison only")
    cv.setNumThreads(1)
    rows=run(generate)
    s.write(HERE/"before.json",rows)
    print(counts(rows))
