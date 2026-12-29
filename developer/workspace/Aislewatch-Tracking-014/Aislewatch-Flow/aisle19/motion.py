"""Temporal calibration with a fixed tracker on independently generated moving products."""
import time,sys
from pathlib import Path
import cv2 as cv
import numpy as np
from aisle18 import nano
from aisle18.replay import load,write,digest,memory
from . import shape

GROUPS = dict(validation=list(range(19100,19148)),calibration=list(range(19200,19248)),
              diagnostic=list(range(19300,19348)))


def provenance(fit):
    return dict(plan=digest(shape.STUDY/"MOTION.md"),module=digest(Path(__file__)),
                model=shape.stamp(),weights=digest(fit/"weights.npz"),groups=GROUPS,
                params=nano.PIN[2],tracker=digest(Path(nano.__file__)))


def render(family):
    r = np.random.default_rng(family)
    col = lambda:tuple(map(int,r.integers(12,243,3)))
    bg = np.full((240,320,3),col(),np.uint8)
    for _ in range(52):
        x,y = map(int,r.integers([0,0],[285,200]))
        bg[y:y+40,x:x+34] = cv.resize(shape.pattern(r,1,family),(34,40))
    for y in range(35,240,55):
        cv.line(bg,(0,y),(319,y),col(),4)
    obj = shape.pattern(r,1,family)
    glove = col()
    w,h = map(int,r.integers(21,56,2))
    start = r.uniform(-80,80)
    sweep = r.uniform(-150,150)
    step = r.uniform(-.25,.3)
    sign = r.choice([-1,1])
    px = r.uniform(0,6)
    shift = r.normal(0,.1,2).clip(-.25,.25)
    scale = np.exp(r.normal(0,.21,2)).clip(.6,1.6)
    for t in range(20):
        u = t/19
        x = round(160+sign*(u-.5)*135+12*np.sin(8*u+px))
        y = round(88+70*u+19*np.cos(7*u+px))
        current = bg.copy()
        cv.line(current,(x,y),(x+37,239),glove,22)
        mat = cv.getRotationMatrix2D((w/2,h/2),start+u*sweep,1+step*u)
        mat[:,2] += [x-w/2,y-h/2]
        mask = cv.warpAffine(np.full((h,w),255,np.uint8),mat,(320,240))>=128
        current[mask] = cv.warpAffine(cv.resize(obj,(w,h)),mat,(320,240))[mask]
        a,b,p,q = cv.boundingRect(mask.astype(np.uint8))
        cv.circle(current,(x+p//2,y+6),7,glove,-1)
        if r.random()<.4:
            current = cv.GaussianBlur(current,(5,5),1.1)
        xy,sz = np.array([a,b]),np.array([p,q])
        est = np.maximum(8,np.round(sz*scale)).astype(int)
        xy0 = np.round(xy+sz*(.5+shift)-est/2).astype(int)
        yield current,np.r_[xy,sz],tuple(map(int,np.r_[xy0,est]))


def labeled(families,params):
    images,targets,ids = [],[],[]
    for f in families:
        tr = cv.TrackerNano_create(params)
        for t,(im,actual,seed) in enumerate(render(f)):
            if t==0:
                tr.init(im,seed)
                box = np.array(seed)
            else:
                ok,b = tr.update(im)
                box = np.array(b)
                if not ok or tr.getTrackingScore()<.50 or min(box[2:])<4:
                    break
            corner,size = box[:2],box[2:]
            images.append(shape.patch(im,np.r_[corner,corner+size]))
            shift = (actual[:2]+.5*actual[2:]-corner-.5*size)/size
            targets.append(np.r_[shift,np.log(actual[2:]/size)])
            ids.append((f,t))
    return np.array(images),np.array(targets),ids


def undo(pred,turn,flip):
    data = pred.copy()
    if flip:
        data[:,0] *= -1
    for _ in range(turn):
        x,y,w,h = data.T
        data = np.stack([-y,x,h,w],axis=1)
    return data


def temporal(values,keys):
    # Median for local offset only. Missing values interrupt a neighborhood.
    lookup = dict(zip(keys,values))
    if len(lookup)!=len(values):
        raise ValueError("Duplicate or missing observations")
    result = []
    for key,t in keys:
        neighborhood = [lookup[key,t]]
        for direction in (-1,1):
            for d in (1,2):
                neighbor = key,t+direction*d
                if neighbor not in lookup:
                    break
                neighborhood.append(lookup[neighbor])
        result.append(np.median(neighborhood,axis=0))
    return np.array(result)


def offsets(net,images,keys):
    variants = []
    for rot in range(4):
        for flip in (False,True):
            current = np.rot90(images,rot,axes=(1,2))
            if flip:
                current = current[:,:,::-1]
            p = shape.predict(net,shape.tensor(np.ascontiguousarray(current)))
            variants.append(undo(p,rot,flip))
    average = np.mean(variants,axis=0)
    return {"single":variants[0],"d4":average,"temporal":temporal(average,keys)}


def alpha(y,d):
    return float(np.clip((d*y).sum()/max(float((d*d).sum()),1e-8),0.,1.))


def controls(variants,weights):
    return dict(variants,half=variants["single"]*.5,
                **{name+"_cal":d*weights[name] for name,d in variants.items()})


def summarize(families,y,d,keys):
    result = shape.measure(y,d)
    a,b = shape.xyxy(y),shape.xyxy(d)
    both = np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).prod(1)
    area = lambda box:(box[:,2:]-box[:,:2]).prod(1)
    q = dict(zip(keys,both/(area(a)+area(b)-both)))
    hits = sum(all(q.get((f,t),0)>=.30 for t in range(20)) for f in families)
    return dict(result,all20=hits,sequences=len(families),missing=len(families)*20-len(y))


def run(models,fit,out):
    shape.setup()
    start = time.perf_counter()
    ids = sum(GROUPS.values(),[])+sum(shape.FAMILIES.values(),[])
    if len(set(ids))!=len(ids):
        raise ValueError("Family overlap")
    params = nano.config(models,2)
    net,_,_ = shape.restore(fit)
    before = provenance(fit)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",before)
    for name,families in GROUPS.items():
        images,y,keys = labeled(families,params)
        d = offsets(net,images,keys)
        if name=="calibration":
            weights = {k:alpha(y,v) for k,v in d.items()}
            write(out/"calibration.json",dict(weights=weights,source=name))
            print(weights,flush=True)
        if name!="validation":
            d = controls(d,weights)
        results = {k:summarize(families,y,v,keys) for k,v in dict(base=np.zeros_like(y),**d).items()}
        write(out/(name+"-metrics.json"),results)
        print(name,[(k,round(v["mean"],3),v["all20"]) for k,v in results.items()],flush=True)
    nano.config(models,2)
    if before!=provenance(fit):
        raise ValueError("Changed inputs")
    write(out/"manifest.json",dict(files={p.name:digest(p) for p in sorted(out.glob("*.json"))},
                research_only=True,status="NO-GO",elapsed_s=time.perf_counter()-start,peak_bytes=memory()))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
