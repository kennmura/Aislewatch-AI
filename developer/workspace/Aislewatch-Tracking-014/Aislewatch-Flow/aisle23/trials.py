"""Procedural paths only. Explicit input order, fresh product pairs, no footage."""
from pathlib import Path
from collections import Counter
import cv2 as cv
import numpy as np
import sys
from aisle18.replay import RUNS,digest,write,load
from . import native as n
from aisle22 import exclusive as e
c=e.c
HERE=RUNS/"native23"
SEEDS=range(81100,81200)
MODES=("regular","turn","cross","copies","hidden","skip","repeat","missing")
POSITIVE=MODES[:3]
W,H=256,160


def scene(seed,mode):
    if mode not in MODES:
        raise ValueError("Unknown fixture")
    rng=np.random.default_rng(seed)
    a,b=rng.integers(15,241,(2,5,3))
    imgs=[cv.resize(c.z.texture.surface(rng,p),(32,32),interpolation=cv.INTER_AREA)
          for p in (a,(a if seed%2 else b))]
    if mode=="copies":
        imgs[1]=imgs[0]
    # The preceding velocity favors passing through in both twins.
    direction=int(rng.choice((-1,1)))
    u,v=map(int,rng.integers((-10,-6),(11,7))) 
    def pos(d,h):
        return [(W//2+u+d*i,H//2+v+h*i) for i in (-direction,direction)]
    initial=pos(24,0)
    if mode=="turn":
        mids=[pos(18,4),pos(20,2)]
        final=initial
    elif mode=="regular":
        mids=[[(x+4*i,y+i) for x,y in initial] for i in (1,2)]
        final=[(x+12,y+3) for x,y in initial]
    else:
        mids=[pos(8,20),pos(-8,20)]
        final=pos(-24,0)
    prior=pos(72,0) if mode!="regular" else [(x-12,y-3) for x,y in initial]
    def box(p):
        x,y=p
        return [(x-16)/W,(y-16)/H,(x+16)/W,(y+16)/H]
    boxes=[[box(p) for p in row] for row in (prior,initial,final)]
    stack=[]
    for i,positions in enumerate((initial,*mids,final)):
        frame=np.full((H,W,3),45,np.uint8)
        for index,(x,y) in enumerate(positions):
            frame[y-16:y+16,x-16:x+16]=imgs[index]
        if i==1 and mode=="hidden":
            frame.fill(45)
        stack.append(frame)
    if mode=="missing":
        boxes[-1][0]=None
    times=[i/30 for i in range(4)]
    if mode=="skip":
        del stack[1],times[1]
    if mode=="repeat":
        times[2]=times[1]
    return stack,times,boxes


def observation(stack,boxes):
    selected=e.select(boxes,(W,H))
    crops=None
    if selected:
        crops=[]
        for frame,row in zip((stack[0],stack[-1]),selected[1][1:],strict=True):
            images=[]
            for box in row:
                l,t,r,b=e.rect(box,(W,H))
                images.append(cv.resize(frame[t:b,l:r],(32,32),interpolation=cv.INTER_AREA))
            crops.append(images)
    return boxes,selected,crops,(W,H)


def trial(seeds,modes,render):
    cv.setNumThreads(1)
    model,cut=c.z.restore(c.FIT)
    result=[]
    for seed in seeds:
        batch=[render(seed,m) for m in modes]
        details=e.score([observation(stack,boxes) for stack,times,boxes in batch],model,cut["learned"])
        for mode,(stack,times,boxes),votes in zip(modes,batch,details,strict=True):
            q=votes["votes"]
            pick,reason=n.decide(stack,times,boxes,q["visual"])
            other,why=n.decide(stack,times,[*boxes[:2],boxes[-1][::-1]],votes["reversed"]["visual"])
            if (pick!=-other or why!=reason or q["both"]!=-votes["reversed"]["both"]
                    or q["visual"]!=-votes["reversed"]["visual"]):
                raise ValueError("Order bias")
            result.append(dict(seed=seed,case=mode,baseline=q["both"],visual=q["visual"],
                               proposed=pick,reverse=other,reason=reason))
    return result


def summary(rows,seeds,modes,positive):
    if [(r["seed"],r["case"]) for r in rows]!=[(s,m) for s in seeds for m in modes]:
        raise ValueError("Incomplete sequence")
    output={}
    for mode in modes:
        hits=[r for r in rows if r["case"]==mode]
        def count(fn):
            return sum(bool(fn(r)) for r in hits)
        if any(r["proposed"]!=-r["reverse"] or r["proposed"] not in (-1,0,1)
              or (r["proposed"] and r["proposed"]!=r["visual"]) for r in hits):
            raise ValueError("Unsupported vote")
        output[mode]=dict(n=len(hits),baseline=count(lambda r:r["baseline"]==1),
            old_wrong=count(lambda r:r["baseline"]==-1),support=count(lambda r:r["proposed"]==1),
            wrong=count(lambda r:r["proposed"]==-1),withheld=count(lambda r:r["proposed"]==0),
            newly_supported=count(lambda r:r["baseline"]!=1 and r["proposed"]==1),
            lost=count(lambda r:r["baseline"]==1 and r["proposed"]!=1),
            reasons=dict(Counter(r["reason"] for r in hits)),visible=mode in positive)
    rejection=[mode for mode,r in output.items() if r["wrong"] or
               (r["support"] if not r["visible"] else r["lost"]) or
               (mode=="turn" and not r["newly_supported"])]
    return dict(counts=output,reject_on=rejection,real_evidence=0,operational=False)


def freeze(here,seeds,modes,extra):
    paths=(Path(n.__file__),Path(__file__),Path(e.__file__),Path(c.__file__),
           Path(c.z.__file__),c.FIT/"frozen.json",c.FIT/"trees.npz",here/"PLAN.md",*extra)
    return dict(files={f.name:digest(f) for f in paths},seeds=[seeds.start,seeds.stop],modes=list(modes),
                cv=cv.__version__,numpy=np.__version__,role="generated only")


def run(here,seeds,modes,positive,render,extra=()):
    spec=freeze(here,seeds,modes,extra)
    if sys.argv[1:]==["--verify"]:
        out=here/"pred"
        if load(out/"freeze.json")!=spec:
            raise ValueError("Different contract")
    elif not sys.argv[1:]:
        out=here/"pred"
        out.mkdir(exist_ok=False)
        write(out/"freeze.json",spec)
    else:
        raise ValueError("Generated suite only")
    rows=trial(seeds,modes,render)
    report=summary(rows,seeds,modes,positive)
    if freeze(here,seeds,modes,extra)!=spec:
        raise ValueError("Input changed")
    for key,data in (("rows",rows),("counts",report)):
        p=out/(key+".json")
        if sys.argv[1:]:
            if load(p)!=data:
                raise ValueError("Replay differed")
        else:
            write(p,data)
    for key,r in report["counts"].items():
        print(key,r,flush=True)
    print("Reject on",report["reject_on"],"Generated only. Disabled.")


if __name__=="__main__":
    run(HERE,SEEDS,MODES,POSITIVE,scene)
