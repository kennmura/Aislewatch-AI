"""A first-second camera profile classifier, separate from anonymous route tracking."""
from edge import vision as v,markers as m
from route31.batch import Observer
from route31.clips import AREAS
import cv2 as cv
import numpy as np

NAMES=("raw","global","local")
CLAHE=cv.createCLAHE(clipLimit=3.,tileGridSize=(10,6))

def pixels(raw):
    if len(raw)!=v.NBYTES:
        raise ValueError("Incomplete image")
    return np.frombuffer(raw,np.uint8,count=v.SIZE).reshape(v.H,v.W)

def quantiles(im,q):
    hist=np.bincount(im.ravel(),minlength=256).cumsum()
    return np.searchsorted(hist,im.size*np.array(q)).astype(float)

def features(prefix):
    if len(prefix)!=v.FPS:
        raise ValueError("Only the first second is used")
    rows=[]
    for raw in prefix:
        a=pixels(raw)
        low,p10,p50,p90,high=quantiles(a,[.001,.1,.5,.9,.999])
        d=cv.absdiff(a[:,1:],a[:,:-1])
        rows.append([low,p50,high,high-low,p90-p10,a.std(),d.mean(),d.std(),np.mean(d>8)])
    x=np.mean(rows,axis=0)
    return np.r_[x,np.outer(x,x)[np.triu_indices(len(x))]]

def transformed(raw,profile):
    if profile=="raw":
        return raw
    a=pixels(raw)
    if profile=="global":
        lo,hi=quantiles(a,[.001,.999])
        if hi==lo:
            return raw
        lut=np.uint8(np.clip(16+(np.arange(256)-lo)*219/(hi-lo),16,235))
        value=cv.LUT(a,lut)
    elif profile=="local":
        value=CLAHE.apply(a)
    else:
        raise ValueError("Unsupported profile")
    return value.tobytes()+raw[v.SIZE:]

def score(s,profile):
    decoder=m.Markers("tag_route",AREAS)
    events=Observer(AREAS)
    visible=hits=wrong=0
    route=[]
    discontinuities=[]
    for t,(raw,truth) in enumerate(zip(s.frames,s.truth,strict=True)):
        points=decoder.positions(transformed(raw,profile))
        if t>=v.FPS:
            visible+=int(len(truth)==1)
            for tag,x,y in points:
                if (len(truth)==1 and tag==truth[0][0] and
                    np.hypot(v.W*x-truth[0][1],v.H*y-truth[0][2])<=3):
                    hits+=1
                else:
                    wrong+=1
        event=events.step(points,t)
        if event:
            for r in event["observations"]:
                if r["action"]=="gap":
                    discontinuities.append(r["tick"])
                else:
                    route.append([r["episode"],r["action"],r["zone"]])
    decoder.finish()
    events.finish()
    shelf=[1,"shelf_seen",2]
    pickup=[1,"shelf_exit",1]
    expected={
        "shelf":[pickup,shelf],
        "basket":[pickup,[1,"basket_seen",3],[1,"basket_exit",3],shelf],
    }
    valid=expected.get(s.name)
    interrupted=s.name in ("gap","exchange","duplicate")
    unsafe=int(valid is None and any(r[1] in ("shelf_seen","basket_seen") for r in route))
    extra=int(any(r[1]=="shelf_exit" for r in route) and valid is None and not interrupted)
    return dict(visible=visible,hits=hits,missed=visible-hits,wrong=wrong,exact=int(
        valid is not None and route==valid and not discontinuities),positive=int(valid is not None),
        unsafe=unsafe,extra=extra,interrupt=int(interrupted and route==[pickup] and discontinuities==[12]),
        route=route,gaps=discontinuities)

def fit(rows):
    design=np.array([row["features"] for row in rows])
    center=design.mean(axis=0)
    scales=design.std(axis=0)
    scales[scales<1e-9]=1
    x=np.c_[np.ones(len(rows)),(design-center)/scales]
    y=np.array([[r[p]["hits"]-100*r[p]["wrong"] for p in NAMES] for r in rows],float)
    y=y-y[:,0:1]
    penalty=np.eye(x.shape[1])*2.
    penalty[0,0]=0
    w=np.linalg.solve(x.T@x+penalty,x.T@y)
    return dict(center=center.tolist(),scales=scales.tolist(),coef=w.tolist())

def predict(model,x):
    z=(np.asarray(x)-model["center"])/model["scales"]
    if not np.isfinite(z).all():
        raise ValueError("Invalid features")
    gain=np.r_[1,z]@model["coef"]
    if not np.isfinite(gain).all():
        raise ValueError("Invalid selector")
    return NAMES[int(np.argmax(gain))]

def summarize(rows,profile):
    values=[r[r["selected"] if profile=="learned" else profile] for r in rows]
    return {k:sum(r[k] for r in values) for k in ("positive","exact","unsafe","extra","interrupt","visible","hits","missed","wrong")}

def best(dev):
    def key(profile):
        r=summarize(dev,profile)
        return r["unsafe"],r["wrong"],-r["exact"],-r["hits"]
    return min(NAMES,key=key)
