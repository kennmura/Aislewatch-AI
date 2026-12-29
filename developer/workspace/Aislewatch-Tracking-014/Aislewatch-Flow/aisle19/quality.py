"""G19. Predict whether a whole-path box correction helps, without seeing item truth."""
from pathlib import Path
import time,sys
import numpy as np
import cv2 as cv
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from aisle18 import nano
from aisle18.replay import RUNS,write,digest,load,memory
from . import shape,motion

STUDY = RUNS/"geometry19"
GROUPS = dict(train=list(range(19400,19496)), validation=list(range(19500,19524)),
              calibration=list(range(19600,19624)),diagnostic=list(range(19700,19724)))


def stamp(fit):
    return dict(quality=digest(Path(__file__)),plan=digest(STUDY/"PLAN.md"),
                split=GROUPS,sklearn=sklearn.__version__,motion=motion.provenance(fit))


def simulated(families,params):
    images,targets,keys = [],[],[]
    for f in families:
        tr = cv.TrackerNano_create(params)
        rng = np.random.default_rng(f)
        for t,(im,gt,seed) in enumerate(motion.render(f)):
            if t==0:
                dx = rng.uniform(-.25,.25,2)
                scale = np.exp(rng.uniform(-.6,.5,2))
                dim = np.maximum(8,np.round(gt[2:]*scale)).astype(int)
                xy = np.rint(gt[:2]+gt[2:]*(.5+dx)-dim*.5).astype(int)
                xy = np.clip(xy,[0,0],[im.shape[1],im.shape[0]]-dim)
                box = np.r_[xy,dim]
                tr.init(im,tuple(map(int,box)))
            else:
                ok,b = tr.update(im)
                box = np.array(b)
                if not ok or tr.getTrackingScore()<.50 or min(box[2:])<4:
                    break
            xy,wh = box[:2],box[2:]
            images.append(shape.patch(im,np.r_[xy,xy+wh]))
            center = (gt[:2]+gt[2:]*.5-xy-wh*.5)/wh
            targets.append(np.r_[center,np.log(gt[2:]/wh)])
            keys.append((f,t))
    return np.array(images),np.array(targets),keys


def appearance(image,offset):
    b = shape.xyxy(offset)
    b = np.clip(np.rint(24+16*b).astype(int),4,44)
    l,t,r,v = b
    if min(r-l,v-t)<4:
        return np.zeros(9)
    im = image.astype("f")/255
    core = im[t:v,l:r]
    mean = core.mean(axis=(0,1))
    outer = im[t-3:v+3,l-3:r+3]
    around = (outer.sum(axis=(0,1))-core.sum(axis=(0,1)))/((r-l+6)*(v-t+6)-(r-l)*(v-t))
    edges = [np.abs(a-b).mean() for a,b in [(im[t:v,l+1],im[t:v,l-2]),
             (im[t:v,r-2],im[t:v,r+1]),(im[t+1,l:r],im[t-2,l:r]),(im[v-2,l:r],im[v+1,l:r])]]
    texture = np.abs(np.diff(core,axis=1)).mean()+np.abs(np.diff(core,axis=0)).mean()
    return np.r_[np.sort(edges),core.std(axis=(0,1)).mean(),np.linalg.norm(mean-around),
                 texture,np.ptp(mean),np.std(edges)]


def features(net,images,keys):
    offsets = []
    for rot in range(4):
        for flip in (False,True):
            x = np.rot90(images,rot,axes=(1,2))
            if flip:
                x = x[:,:,::-1]
            out = shape.predict(net,shape.tensor(np.ascontiguousarray(x)))
            offsets.append(motion.undo(out,rot,flip))
    offset = np.mean(offsets,axis=0)
    scatter = np.std(offsets,axis=0)
    smooth = motion.temporal(offset,keys)
    orig = np.array([appearance(im,np.zeros(4)) for im in images])
    new = np.array([appearance(im,d) for im,d in zip(images,offset)])
    values = np.c_[offset,np.abs(offset),scatter,smooth,np.abs(offset-smooth),orig,new,new-orig]
    return values.astype("f"),offset


def overlaps(y,d):
    a,b = shape.xyxy(y),shape.xyxy(d)
    area = lambda v:(v[:,2:]-v[:,:2]).prod(1)
    both = np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).prod(1)
    return both/(area(a)+area(b)-both)


def export(model):
    return {str(i):np.c_[tree.tree_.children_left,tree.tree_.children_right,tree.tree_.feature,
              tree.tree_.threshold,tree.tree_.value[:,0,0]] for i,tree in enumerate(model.estimators_)}


def predict(trees,x):
    if len(trees)!=64 or not np.isfinite(x).all():
        raise ValueError("Invalid forest inputs")
    result = np.zeros(len(x))
    for i in range(64):
        tree = trees[str(i)]
        nodes = np.zeros(len(x),int)
        for _ in range(10):
            ix = np.where(tree[nodes,0]>=0)[0]
            if not len(ix):
                break
            branch = tree[nodes[ix]]
            move = x[ix,branch[:,2].astype(int)]>branch[:,3]
            nodes[ix] = branch[np.arange(len(ix)),move.astype(int)].astype(int)
        if np.any(tree[nodes,0]>=0):
            raise ValueError("Unsupported depth")
        result += tree[nodes,4]/len(trees)
    return result


def averaged(values,keys,proposals):
    by_track = {}
    for (item,t),v in zip(keys,values,strict=True):
        if 0<=t/10-proposals[item]<1.5:
            by_track.setdefault(item,[]).append(v)
    decisions = {k:float(np.mean(v)) for k,v in by_track.items()}
    return np.array([decisions.get(k,-1.) for k,_ in keys])


def evaluate(families,keys,overlap):
    lookup = dict(zip(keys,overlap))
    q = np.array([[lookup.get((f,t),0) for t in range(20)] for f in families])
    return dict(complete=int((q.min(axis=1)>=.30).sum()),tracks=len(q),
                mean=float(q.mean()),observations=int((q>=.30).sum()),missing=int(q.size-len(keys)))


def determine(families,keys,a,b,p):
    options = [-1.,0.,1.,*map(float,np.unique(p))]
    # Strictly above the chosen cutoff. Larger thresholds keep the original box.
    scores = []
    for cut in options:
        q = evaluate(families,keys,np.where(p>cut,b,a))
        scores.append((q["complete"],q["mean"],cut))
    return max(scores)[-1]


def fit(models,source,out):
    shape.setup()
    start = time.perf_counter()
    receipt = stamp(source)
    groups = sum(GROUPS.values(),[])+sum(motion.GROUPS.values(),[])+sum(shape.FAMILIES.values(),[])
    if len(groups)!=len(set(groups)):
        raise ValueError("Shared simulation")
    params = nano.config(models,2)
    net,_,_ = shape.restore(source)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for name,families in GROUPS.items():
        images,y,keys = simulated(families,params)
        x,d = features(net,images,keys)
        a,b = overlaps(y,np.zeros_like(y)),overlaps(y,d)
        if name=="train":
            model = ExtraTreesRegressor(n_estimators=64,max_depth=10,min_samples_leaf=8,
                               random_state=19029,n_jobs=1).fit(x,b-a)
            trees = export(model)
            np.savez_compressed(out/"policy.npz",**trees)
        p = predict(trees,x)
        if not np.allclose(p,model.predict(x),atol=1e-8):
            raise ValueError("Export mismatch")
        whole = averaged(p,keys,dict.fromkeys(families,0.))
        if name=="calibration":
            cut = determine(families,keys,a,b,whole)
            write(out/"operating.json",dict(cut=cut,source=name))
        threshold = cut if name in ("calibration","diagnostic") else 0.
        scores = {"base":a,"correct":b,"whole":np.where(whole>threshold,b,a),
                  "individual":np.where(p>threshold,b,a)}
        data = {key:evaluate(families,keys,row) for key,row in scores.items()}
        write(out/(name+".json"),data)
        print(name,threshold,[(k,z["complete"],round(z["mean"],4)) for k,z in data.items()],flush=True)
    if stamp(source)!=receipt:
        raise ValueError("Dependencies changed")
    nano.config(models,2)
    write(out/"manifest.json",dict(research_only=True,elapsed_s=time.perf_counter()-start,peak_bytes=memory(),
            sha256={p.name:digest(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    fit(*map(Path,sys.argv[1:]))
