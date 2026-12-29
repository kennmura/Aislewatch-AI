"""C22 competition veto. Only previously generated or retired automatic product observations."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import time,sys
import numpy as np
import cv2 as cv
from aisle18 import measure
from aisle18.replay import RUNS,CASES,digest,inputs,write,memory,load
from aisle19 import full
from aisle20 import texture_eval
from aisle21 import transition as z

HERE=RUNS/"contest22"
FIT=z.HERE/"fit"
ARMS=("motion","visual","both")
MODES=("regular","palette","turn","cross","hidden","copies")
SEEDS=range(72000,72100)


def vote(cost,cut=None):
    """Strict preference by both old items and both current items. Ties are unknown."""
    q=np.array(cost,dtype=float)
    if q.shape!=(2,2) or not np.isfinite(q).all():
        raise ValueError("Bad comparison")
    same=min(q[0,0],q[1,1])
    cross=min(q[1,0],q[0,1])
    if same>max(q[0,1],q[1,0]) and (cut is None or same>=cut):
        return 1
    if cross>max(q[0,0],q[1,1]) and (cut is None or cross>=cut):
        return -1
    return 0


def combine(m,a):
    return dict(motion=m,visual=a,both=m if m==a else 0)


def allowed(boxes):
    if boxes is None or any(b is None for pair in boxes for b in pair):
        return False
    b=np.array(boxes,dtype=float)
    if (b.shape!=(3,2,4) or not np.isfinite(b).all() or b.min()<0 or b.max()>1 or
            np.any(b[:,:,2:]<=b[:,:,:2])):
        raise ValueError("Malformed geometry")
    for u,v in b:
        if np.all(np.minimum(u[2:],v[2:])>np.maximum(u[:2],v[:2])):
            return False
    return True


def motion(boxes,shape):
    b=np.asarray(boxes)
    xy=(b[:,:,2:]+b[:,:,:2])*.5
    predicted=xy[1]+(xy[1]-xy[0])
    delta=(predicted[:,None,:]-xy[2,None,:,:])*np.asarray(shape)
    return -np.linalg.norm(delta,axis=2)


def compare(rows,model,cut):
    """No interpolation, missing frames or one-sided guesses."""
    features=[]
    order=[]
    scores=[]
    for i,(boxes,images,shape) in enumerate(rows):
        if not allowed(boxes) or images is None:
            scores.append(dict(reason="incomplete_or_overlap",votes=combine(0,0),reversed=combine(0,0)))
            continue
        if len(images)!=2 or any(len(p)!=2 for p in images):
            raise ValueError("Visibility record")
        motion_cost=motion(boxes,shape)
        features.extend(z.pair(a,b) for a in images[0] for b in images[1])
        order.append(i)
        scores.append(dict(motion=motion_cost.tolist()))
    if features:
        raw=z.predict(model,np.stack(features)).reshape(-1,2,2)
        for i,similarity in zip(order,raw,strict=True):
            s=scores[i]
            movement=np.array(s["motion"])
            s["visual"]=similarity.tolist()
            s["votes"]=combine(vote(movement),vote(similarity,cut))
            s["reversed"]=combine(vote(movement[:,::-1]),vote(similarity[:,::-1],cut))
    return scores


def controls(seed):
    # Independent packages with shared palette for the second arm.
    rng=np.random.default_rng(seed)
    a,b=rng.integers(20,235,(2,5,3))
    one,two,alt=[z.texture.surface(rng,p) for p in (a,b,a)]
    def render(im):
        m=cv.getRotationMatrix2D((19.5,24.5),rng.uniform(-16,16),rng.uniform(.55,.72))
        m[:,2]+=np.array([-4.,-9.])+rng.normal(0,1.3,2)
        return cv.warpAffine(im,m,(32,32),borderMode=cv.BORDER_REFLECT)
    p=[render(one) for _ in range(2)]
    q=[render(two) for _ in range(2)]
    u=[render(alt) for _ in range(2)]
    def box(x,y):
        return [x-.05,y-.06,x+.05,y+.06]
    # Protect both sides of the longest path, including box width and drift.
    center=rng.uniform(.42,.58,2)
    velocity=rng.uniform(-.03,.03,2)
    h=rng.uniform(.08,.11)
    def frame(t,d):
        x,y=center+velocity*t
        return [box(x-d*h,y),box(x+d*h,y)]
    normal=[frame(t,1) for t in (-1,0,1)]
    for mode in MODES:
        boxes=normal
        other=q
        if mode=="palette":
            other=u
        if mode in ("turn","cross"):
            boxes=[frame(-1,3),frame(0,1),frame(1,2 if mode=="turn" else -1)]
        if mode=="hidden":
            boxes=[normal[0],normal[1],[normal[2][0],None]]
        if mode=="copies":
            other=p
        yield (boxes,[(p[0],other[0]),(p[1],other[1])],(640,480))


def competition(rows):
    table=defaultdict(dict)
    for tr in rows:
        key=tr["item_id"]
        for p in tr["points"]:
            n=round(p[0]*10)
            if key in table[n] or abs(n/10-p[0])>1e-6:
                raise ValueError("Nonunique time or product")
            table[n][key]=p[1:5] if p[1] is not None and p[0] not in tr["disputes"] else None
    todo=[]
    requests=defaultdict(list)
    for n,pairs in sorted(table.items()):
        for keys in combinations(sorted(pairs),2):
            boxes=[[table.get(t,{}).get(key) for key in keys] for t in (n-2,n-1,n)]
            todo.append((n,keys,boxes))
            if allowed(boxes):
                for t in (n-1,n):
                    for key in keys:
                        requests[3*t].append((key,t,table[t][key]))
    return todo,requests


def stamp():
    return dict(plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),model=digest(FIT/"frozen.json"),
                sources=digest(full.HERE/"native"/"predictions.json"),controls=[SEEDS.start,SEEDS.stop],
                modes=list(MODES),extract=digest(Path(texture_eval.__file__)),operational=False)


def run(media,out):
    start=time.perf_counter()
    cv.setNumThreads(1)
    before=stamp()
    out.mkdir(exist_ok=False)
    write(out/"freeze.json",before)
    model,cut=z.restore(FIT)
    threshold=cut["learned"]
    rows=[r for seed in SEEDS for r in controls(seed)]
    scores=compare(rows,model,threshold)
    write(out/"generated.json",scores)
    print("Generated",len(scores),flush=True)
    del rows
    for k,(end,_) in CASES.items():
        p,_=inputs(media,k)
        raw=measure.verified(full.HERE/"native",k)
        if digest(p)!=raw["source_sha256"]:
            raise ValueError("Unrecognized diagnostic")
        cap=cv.VideoCapture(str(p),cv.CAP_FFMPEG)
        try:
            shape=(int(cap.get(3)),int(cap.get(4)))
        finally:
            cap.release()
        if min(shape)<=0:
            raise ValueError("Invalid dimensions")
        todo,requests=competition(raw["tracks"])
        chips=texture_eval.extract(p,requests,end)
        rows=[]
        for n,keys,boxes in todo:
            images=None
            if allowed(boxes):
                images=[[chips[key,t] for key in keys] for t in (n-1,n)]
            rows.append((boxes,images,shape))
        results=compare(rows,model,threshold)
        records=[dict(r,tick=t,products=list(keys)) for r,(t,keys,_) in zip(results,todo,strict=True)]
        write(out/(k+".json"),dict(rows=records,source=digest(p),shape=shape,staff=None,placement=None))
        print(k,len(todo),len(chips),flush=True)
        del rows,chips
    if stamp()!=before:
        raise ValueError("Modified inputs")
    write(out/"predictions.json",dict(files={name:digest(out/(name+".json")) for name in ["generated",*CASES]},
            elapsed_s=time.perf_counter()-start,peak_bytes=memory(),commercial_release=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
