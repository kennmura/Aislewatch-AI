"""S23. Offline two-plane agreement, restricted to generated translations."""
from pathlib import Path
import cv2 as cv
import numpy as np
import sys
from . import trials as t
from . import native as n
from aisle18.replay import RUNS,load,write
from collections import Counter

HERE=RUNS/"shake23"
SEEDS=range(81800,81900)
MODES=("regular","turn","cross","copies","hidden","skip","disputed","blank","weak","rotating")
POSITIVE=("regular","turn","cross","weak","rotating")


def scene(seed,mode):
    if mode not in MODES:
        raise ValueError("Unknown control")
    use=mode if mode in t.MODES else ("regular" if mode=="weak" else "cross")
    images,times,boxes=t.scene(seed,use)
    rng=np.random.default_rng(seed+300000)
    backdrop=rng.integers(10,220,images[0].shape,dtype=np.uint8)
    backdrop=cv.GaussianBlur(backdrop,(3,3),.8)
    backdrop[32:-32]=45
    if mode=="blank":
        backdrop.fill(45)
    direction=int(rng.choice((-1,1)))
    size=2 if mode=="weak" else int(rng.integers(17,23))
    result=[]
    for frame,s in zip(images,times,strict=True):
        i=round(30*s)
        frame=frame.copy()
        frame[:32]=backdrop[:32]
        frame[-32:]=backdrop[-32:]
        if mode=="rotating":
            foreground=np.uint8(np.any(frame!=45,axis=2))
            foreground[:32]=foreground[-32:]=0
            _,_,components,_=cv.connectedComponentsWithStats(foreground)
            for x,y,w,h,a in components[1:]:
                if (w,h)!=(32,32):
                    raise ValueError("Fixture isolation")
                patch=frame[y:y+32,x:x+32]
                rot=cv.getRotationMatrix2D((15.5,15.5),i*11,1)
                patch[:]=cv.warpAffine(patch,rot,(32,32),borderMode=cv.BORDER_REFLECT)
        if i in (1,2):
            dx=direction*size*(3-2*i)
            frame=np.roll(frame,dx,axis=1)
            if mode=="disputed":
                frame[-32:]=np.roll(backdrop[-32:],-dx,axis=1)
        ok,data=cv.imencode(".jpg",frame,[cv.IMWRITE_JPEG_QUALITY,76])
        if not ok:
            raise ValueError("JPEG")
        result.append(cv.imdecode(data,cv.IMREAD_COLOR))
    return result,times,boxes


def measure(images):
    if len(images)!=4 or any(type(a) is not np.ndarray or a.shape!=(160,256,3)
                            or a.dtype!=np.uint8 for a in images):
        return None
    def background(frame):
        return [np.float32(cv.cvtColor(frame[s],cv.COLOR_BGR2GRAY))
                for s in (slice(0,32),slice(-32,None))]
    first=background(images[0])
    offsets=[(0,0)]
    for image in images[1:]:
        shifts=[]
        for ref,now in zip(first,background(image),strict=True):
            if ref.std()<1 or now.std()<1:
                return None
            (x,y),strength=cv.phaseCorrelate(ref,now)
            if not np.isfinite([x,y,strength]).all() or strength<.30 or np.hypot(x,y)>24:
                return None
            shifts.append(np.array([x,y]))
        if np.linalg.norm(shifts[1]-shifts[0])>1.5:
            return None
        offsets.append(tuple(map(round,np.mean(shifts,axis=0))))
    if offsets[-1]!=(0,0):
        return None
    return offsets


def aligned(images,times,boxes,visual):
    if not visual:
        return 0,"appearance"
    offsets=measure(images)
    if offsets is None:
        return 0,"background"
    # Crop down to the common observed area, without any fabricated pixels.
    width,height=t.W,t.H
    x0=max(-x for x,y in offsets)
    y0=max(-y for x,y in offsets)
    x1=min(width-x for x,y in offsets)
    y1=min(height-y for x,y in offsets)
    crops=[np.ascontiguousarray(im[y0+y:y1+y,x0+x:x1+x])
            for im,(x,y) in zip(images,offsets,strict=True)]
    new=[]
    for row in boxes:
        boxes2=[]
        for b in row:
            if b is None:
                return 0,"box"
            l,u,r,d=t.e.rect(b,(width,height))
            if l<x0 or r>x1 or u<y0 or d>y1:
                return 0,"edge"
            boxes2.append([(l-x0)/(x1-x0),(u-y0)/(y1-y0),(r-x0)/(x1-x0),(d-y0)/(y1-y0)])
        new.append(boxes2)
    return n.decide(crops,times,new,visual)


def assess(seeds,modes,positive,render,policy):
    cv.setNumThreads(1)
    model,cut=t.c.z.restore(t.c.FIT)
    raw=[]
    corrected=[]
    for seed in seeds:
        batch=[render(seed,m) for m in modes]
        details=t.e.score([t.observation(stack,boxes) for stack,times,boxes in batch],model,cut["learned"])
        for mode,(stack,times,boxes),votes in zip(modes,batch,details,strict=True):
            for container,fn in ((raw,n.decide),(corrected,policy)):
                pick,reason=fn(stack,times,boxes,votes["votes"]["visual"])
                other,why=fn(stack,times,[*boxes[:2],boxes[2][::-1]],votes["reversed"]["visual"])
                if pick!=-other or why!=reason:
                    raise ValueError("Asymmetric assignment")
                container.append(dict(seed=seed,case=mode,baseline=votes["votes"]["both"],
                      proposed=pick,visual=votes["votes"]["visual"],reverse=other,reason=reason))
    def summarize(entries):
        return t.summary(entries,seeds,modes,positive)["counts"]
    report=dict(raw=summarize(raw),corrected=summarize(corrected),changes={},reject_on=[],
                real_evidence=0,operational=False)
    for mode in modes:
        pairs=[(a["proposed"],b["proposed"]) for a,b in zip(raw,corrected,strict=True)
               if a["case"]==mode]
        lost=sum(i==1 and j!=1 for i,j in pairs)
        gained=sum(i!=1 and j==1 for i,j in pairs)
        report["changes"][mode]=dict(lost=lost,gained=gained)
        r=report["corrected"][mode]
        if r["wrong"] or (r["support"] if mode not in positive else lost) or (mode=="turn" and not gained):
            report["reject_on"].append(mode)
    return raw,corrected,report


def run(here,seeds,modes,positive,render,policy,extra=()):
    spec=lambda:t.freeze(here,seeds,modes,[Path(__file__),*extra])
    fixed=spec()
    verify=sys.argv[1:]==["--verify"]
    out=here/"pred"
    if verify:
        if load(out/"freeze.json")!=fixed:
            raise ValueError("Different contract")
    elif not sys.argv[1:]:
        out.mkdir(exist_ok=False)
        write(out/"freeze.json",fixed)
    else:
        raise ValueError("Use generated suite only")
    raw,corrected,report=assess(seeds,modes,positive,render,policy)
    if fixed!=spec():
        raise ValueError("Changed source")
    for key,data in (("raw",raw),("corrected",corrected),("counts",report)):
        path=out/(key+".json")
        if verify:
            if load(path)!=data:
                raise ValueError("Replay mismatch")
        else:
            write(path,data)
    for m in modes:
        r=report["corrected"][m]
        print(m,r["baseline"],report["raw"][m]["support"],r["support"],r["wrong"],
              r["reasons"],report["changes"][m],flush=True)
    print("Reject on",report["reject_on"],"Generated only. Disabled.")


if __name__=="__main__":
    run(HERE,SEEDS,MODES,POSITIVE,scene,aligned)
