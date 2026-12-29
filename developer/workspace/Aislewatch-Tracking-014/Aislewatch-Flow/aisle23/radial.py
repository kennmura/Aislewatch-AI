"""A23 visual assignment. Generated surfaces only. No CLI media path."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import cv2 as cv
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from aisle18.replay import RUNS,digest,load,write,memory
from aisle21 import transition as z
from aisle22 import contest as c

HERE=RUNS/"radial23"
SPLIT=dict(train=range(91000,93000),validation=range(93000,93400),calibration=range(93400,94000),
           diagnostic=range(94000,94600),shift=range(94600,94900))
FIT=HERE/"fit"
THETA=np.arange(48)*np.pi/24
RADII=np.array([3,6,9,12,14])[:,None]
X=np.float32(15.5+RADII*np.cos(THETA))
Y=np.float32(15.5+RADII*np.sin(THETA))
DEPTHS=(4,7,10)
MODELS=("z21","z21_guard","refit","refit_guard","radial","radial_guard")


def rings(im):
    if im.shape!=(32,32,3) or im.dtype!=np.uint8:
        raise ValueError("Unexpected product crop")
    px=cv.remap(im,X,Y,cv.INTER_LINEAR).astype(float)/255
    spectrum=np.abs(np.fft.rfft(px,axis=1))[:,1:7,:]/48
    return np.column_stack((px.mean(1),px.std(1),spectrum.reshape(5,18)))


def plus(a,b):
    d=np.abs(a-b)
    return np.r_[d[:,:3].mean(1),d[:,3:6].mean(1),d[:,6:].mean(1),
                 d[:,6:].reshape(5,6,3).mean((0,2)),d.mean(),d.max()]


def views(seed,shift=False):
    rng=np.random.default_rng(seed)
    a,b=rng.integers(18,239,(2,5,3))
    products=[cv.resize(z.texture.surface(rng,p),(32,32),interpolation=cv.INTER_AREA)
              for p in (a,a if seed%2 else b)]
    base=float(rng.uniform(-180,180))
    turn=float(rng.uniform(20,70)*rng.choice((-1,1)))
    def render(image,instant):
        angle=base+instant*turn+rng.uniform(-12,12)
        radius=.12 if shift else .05
        mat=cv.getRotationMatrix2D((15.5,15.5),angle,rng.uniform(1-radius,1+radius))
        mat[:,2]+=rng.normal(0,1.75 if shift else .6,2)
        shot=cv.warpAffine(image,mat,(32,32),borderMode=cv.BORDER_REFLECT)
        if shift:
            cv.circle(shot,(int(rng.choice([0,31])),int(rng.integers(3,29))),
                      int(rng.integers(5,13)),tuple(map(int,rng.integers(22,214,3))),-1)
            shot=cv.GaussianBlur(shot,(5,5),float(rng.uniform(.4,1.4)))
        shot=np.clip(shot.astype(float)*rng.uniform(.82,1.13)+rng.normal(0,3,shot.shape),0,255).astype(np.uint8)
        ok,enc=cv.imencode(".jpg",shot,[cv.IMWRITE_JPEG_QUALITY,int(rng.integers(55,91))])
        if not ok:
            raise ValueError("Missing sample")
        return cv.imdecode(enc,cv.IMREAD_COLOR)
    ordinary=[[render(p,i) for p in products] for i in range(2)]
    identical=[[render(products[0],i),render(products[0],i)] for i in range(2)]
    return ordinary,identical


def features(images):
    chips=[[rings(im) for im in row] for row in images]
    values=[np.r_[z.pair(a,b),plus(chips[0][i],chips[1][j])]
            for i,a in enumerate(images[0]) for j,b in enumerate(images[1])]
    return np.array(values,np.float32)


def make(split):
    data=[]
    for seed in SPLIT[split]:
        pair,aliases=views(seed,split=="shift")
        data.append([features(pair)] if split in ("train","validation") else [features(pair),features(aliases)])
    x=np.array(data,np.float32)
    if not np.isfinite(x).all() or x.shape[2:]!=(4,37):
        raise ValueError("Missing visual measurements")
    return x


def predict(trees,x,size):
    return z.predict(trees,x[:,:,:,:size].reshape(-1,size)).reshape(len(x),x.shape[1],2,2)


def confidence(q):
    same=np.minimum(q[...,0,0],q[...,1,1])
    alternative=np.maximum(q[...,0,1],q[...,1,0])
    return same,same-alternative


def vote(q,cut,lead):
    if q.shape[-2:]!=(2,2) or not np.isfinite(q).all() or np.min(q)<0 or np.max(q)>1:
        raise ValueError("Invalid scores")
    def side(x):
        same,gap=confidence(x)
        return (same>=cut)&(gap>lead)
    return side(q).astype(int)-side(q[...,::-1]).astype(int)


def calibrate(q,existing=None):
    matched,_=confidence(q[:,0])
    rivals=np.maximum(q[:,0,0,1],q[:,0,1,0])
    limit=z.burst.limit(np.column_stack((matched,rivals))) if existing is None else existing
    ambiguity=[0.]
    for cases in (q[:,1],q[:,1,:,::-1]):
        same,lead=confidence(cases)
        ambiguity.extend(lead[same>=limit].tolist())
    return dict(cut=float(limit),gap=float(max(ambiguity)))


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),reference=z.stamp(),
                original=digest(c.FIT/"frozen.json"),seed=310889,depths=list(DEPTHS),
                splits={k:[v.start,v.stop] for k,v in SPLIT.items()},python=sys.version.split()[0],
                opencv=cv.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                generated_only=True,commercial_release=False)


def train():
    cv.setNumThreads(1)
    start=perf_counter()
    if FIT.exists():
        raise ValueError("Use a fresh research run")
    FIT.mkdir()
    spec=stamp()
    write(FIT/"start.json",spec)
    training=make("train")
    validation=make("validation")
    calibration=make("calibration")
    print("Generated",training.shape,validation.shape,calibration.shape,flush=True)
    old,cut=z.restore(c.FIT)
    frozen={"z21":dict(size=14,**calibrate(predict(old,calibration,14),cut["learned"]))}
    for arm,size in [("refit",14),("radial",37)]:
        x=training[:,:,:,:size].reshape(-1,size)
        y=np.tile([1.,0.,0.,1.],len(training))
        best=-1
        rankings={}
        for depth in DEPTHS:
            est=ExtraTreesRegressor(n_estimators=64,max_depth=depth,min_samples_leaf=6,
                                    random_state=spec["seed"],n_jobs=1)
            est.fit(x,y)
            trees=z.export(est)
            scores=predict(trees,validation,size)
            expected=est.predict(validation[:,:,:,:size].reshape(-1,size))
            if not np.allclose(scores.ravel(),expected,atol=1e-10,rtol=0):
                raise ValueError("Export mismatch")
            value=int((vote(scores,0,0)==1).sum())
            rankings[str(depth)]=value
            if value>best:
                chosen=trees
                best=value
                selected=depth
        path=FIT/(arm+".npz")
        np.savez_compressed(path,**chosen)
        frozen[arm]=dict(size=size,model=digest(path),depth=selected,validation=rankings,
                         **calibrate(predict(chosen,calibration,size)))
        print(arm,frozen[arm],flush=True)
    if spec!=stamp():
        raise ValueError("Changed dependencies")
    write(FIT/"frozen.json",dict(stamp=spec,models=frozen,peak_bytes=memory(),elapsed_s=perf_counter()-start))


def restore():
    spec=load(FIT/"frozen.json")
    if spec["stamp"]!=stamp():
        raise ValueError("Changed model environment")
    out={}
    for key,metadata in spec["models"].items():
        if key=="z21":
            trees,cut=z.restore(c.FIT)
            if cut["learned"]!=metadata["cut"]:
                raise ValueError("Changed comparator")
        else:
            path=FIT/(key+".npz")
            if digest(path)!=metadata["model"]:
                raise ValueError("Corrupt model")
            with np.load(path,allow_pickle=False) as bundle:
                trees=dict(bundle)
        out[key]=(trees,metadata)
    return out


def compare(models,x):
    out={}
    for name,(trees,meta) in models.items():
        q=predict(trees,x,meta["size"])
        for ext in ("","_guard"):
            rule=[meta["cut"],meta["gap"] if ext else 0.]
            assignment=vote(q,*rule)
            if not np.array_equal(-assignment,vote(q[...,::-1],*rule)):
                raise ValueError("Order inconsistency")
            out[name+ext]=assignment
    return out


def findings(trials):
    if tuple(trials)!=MODELS:
        raise ValueError("Missing arm")
    keep=trials["z21"][:,0]==1
    results={}
    for name,trial in trials.items():
        if trial.shape!=(len(keep),2) or not np.isin(trial,[-1,0,1]).all():
            raise ValueError("Invalid vote")
        same=trial[:,0]==1
        wrong=int((trial[:,0]==-1).sum())
        aliases=int((trial[:,1]!=0).sum())
        gained=int((same&~keep).sum())
        lost=int((~same&keep).sum())
        results[name]=dict(n=len(same),correct=int(same.sum()),wrong=wrong,pending=int((trial[:,0]==0).sum()),
                       gained=gained,lost=lost,resolved_copies=aliases,
                       reject=bool(wrong or aliases or lost or not gained))
    return results


def evaluate(verify=False):
    start=perf_counter()
    cv.setNumThreads(1)
    models=restore()
    pin=digest(FIT/"frozen.json")
    dest=HERE/"results"
    if not verify:
        dest.mkdir(exist_ok=False)
    reports={}
    for split in ("diagnostic","shift"):
        observations=compare(models,make(split))
        reports[split]=findings(observations)
        rows=dict(frozen=pin,split=split,rows=[dict(seed=seed,assignments={k:v[i].tolist()
             for k,v in observations.items()}) for i,seed in enumerate(SPLIT[split])])
        file=dest/(split+".json")
        if verify:
            if rows!=load(file):
                raise ValueError("Changed observations")
        else:
            write(file,rows)
        print(split,reports[split],flush=True)
    if pin!=digest(FIT/"frozen.json"):
        raise ValueError("Changed fit")
    if verify:
        if load(dest/"score.json")["reports"]!=reports:
            raise ValueError("Changed summary")
    else:
        write(dest/"score.json",dict(frozen=pin,reports=reports,elapsed_s=perf_counter()-start,
              peak_bytes=memory(),commercial_release=False))


if __name__=="__main__":
    if not sys.argv[1:]:
        train()
        evaluate()
    elif sys.argv[1:]==["--verify"]:
        evaluate(True)
    else:
        raise ValueError("No external input permitted")
