"""B23. Pair-level visual ambiguity. Development with procedural pairs only."""
from pathlib import Path
from time import perf_counter
import sys
import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from . import radial as a
from aisle18.replay import RUNS,digest,load,write,memory

HERE=RUNS/"symmetric23"
FIT=HERE/"fit"
SPLITS=dict(train=range(105000,106200),validation=range(106200,106500),
            calibration=range(106500,106900),diagnostic=range(106900,107400))
ENV=("ordinary","blocked")
ARMS=("ordinary","mixed")


def assemble(original,within):
    def bounds(x):
        return np.r_[x.min(0),x.max(0)]
    same=bounds(original[[0,3]])
    other=bounds(original[[1,2]])
    pair=bounds(within.mean(1))
    return np.array([np.r_[same,other,pair],np.r_[other,same,pair]],dtype=np.float32)


def features(chips):
    original=a.features(chips)
    within=np.stack([a.features([row,row])[[1,2]] for row in chips])
    joint=assemble(original,within)
    # Check both raw sampling orders. Within-frame terms have directions too.
    for order,flip1,flip2 in (([1,0,3,2],0,1),([2,3,0,1],1,0),([3,2,1,0],1,1)):
        terms=np.stack([within[0,::1-2*flip1],within[1,::1-2*flip2]])
        if not np.array_equal(joint[::1-2*(flip1^flip2)],assemble(original[order],terms)):
            raise ValueError("Permutation dependence")
    return original,joint


def examples(split):
    early=[]
    jointly=[]
    for seed in SPLITS[split]:
        examples=[[features(chips) for chips in a.views(seed,shift)] for shift in (False,True)]
        early.append([[orig for orig,joint in view] for view in examples])
        jointly.append([[joint for orig,joint in view] for view in examples])
    return np.array(early),np.array(jointly)


def spec():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),base=a.stamp(),
            models=digest(a.FIT/"frozen.json"),seed=519311,groups={k:[v.start,v.stop] for k,v in SPLITS.items()},
            generated_only=True,commercial_release=False)


def estimates(trees,x):
    y=a.z.predict(trees,x.reshape(-1,222)).reshape(*x.shape[:-1])
    return (y[...,0]-y[...,1])*.5


def apply(values,cut):
    if not np.isfinite(values).all() or np.max(np.abs(values))>1.0000001 or not 0<=cut<=1.000001:
        raise ValueError("Invalid votes")
    return np.sign(values).astype(int)*(np.abs(values)>cut)


def threshold(values):
    if len(values)==0 or values.ndim!=3 or values.shape[1:]!=(2,2) or not np.isfinite(values).all():
        raise ValueError("Bad calibration")
    return float(max(0.,np.max(-values[...,0]),np.max(np.abs(values[...,1]))))


def fit():
    FIT.mkdir(exist_ok=False)
    before=spec()
    start=perf_counter()
    write(FIT/"start.json",before)
    data={}
    for tag in ("train","validation","calibration"):
        data[tag]=examples(tag)[1]
        print(tag,data[tag].shape,flush=True)
    models={}
    for arm in ARMS:
        x=data["train"][:,:(1 if arm=="ordinary" else 2)].reshape(-1,222)
        y=np.tile([1.,-1.,0.,0.],len(x)//4)
        best=float("inf")
        losses={}
        for depth in a.DEPTHS:
            est=ExtraTreesRegressor(n_estimators=64,max_depth=depth,min_samples_leaf=6,n_jobs=1,
                                    random_state=before["seed"])
            est.fit(x,y)
            trees=a.z.export(est)
            check=data["validation"]
            raw=est.predict(check.reshape(-1,222)).reshape(*check.shape[:-1])
            values=estimates(trees,check)
            if not np.allclose(values,(raw[...,0]-raw[...,1])*.5,atol=1e-10,rtol=0):
                raise ValueError("Export mismatch")
            err=float(np.mean((values-np.array([1.,0.]))**2))
            losses[str(depth)]=err
            if err<best:
                best,chosen,selected=err,trees,depth
        q=estimates(chosen,data["calibration"])
        cut=threshold(q)
        decisions=apply(q,cut)
        if (decisions[...,0]<0).any() or (decisions[...,1]!=0).any():
            raise ValueError("Invalid calibration rule")
        path=FIT/(arm+".npz")
        np.savez_compressed(path,**chosen)
        models[arm]=dict(validation=losses,depth=selected,cut=cut,model=digest(path),
                    calibration_supported=(decisions[...,0]>0).sum(0).tolist())
        print(arm,models[arm],flush=True)
    if before!=spec():
        raise ValueError("Training changed")
    write(FIT/"frozen.json",dict(stamp=before,models=models,elapsed_s=perf_counter()-start,peak_bytes=memory()))


def restore():
    record=load(FIT/"frozen.json")
    if record["stamp"]!=spec() or tuple(record["models"])!=ARMS:
        raise ValueError("Changed B23")
    models={}
    for name,info in record["models"].items():
        path=FIT/(name+".npz")
        if digest(path)!=info["model"]:
            raise ValueError("Signature mismatch")
        with np.load(path,allow_pickle=False) as src:
            models[name]=dict(src),info["cut"]
    return models


def grade(assignment):
    output={}
    for name,rows in assignment.items():
        if rows.shape!=(len(SPLITS["diagnostic"]),2) or not np.isin(rows,[-1,0,1]).all():
            raise ValueError("Bad ledger")
        good=rows[:,0]==1
        old=assignment["z21"][:,0]==1
        bad=int((rows[:,0]==-1).sum())
        copies=int((rows[:,1]!=0).sum())
        gain=int((good&~old).sum())
        loss=int((old&~good).sum())
        output[name]=dict(n=len(rows),supported=int(good.sum()),wrong=bad,ambiguous_accepted=copies,
            gained=gain,lost=loss,declined=int((rows[:,0]==0).sum()),
            rejected=bool(bad or copies or loss or not gain))
    return output


def evaluate(verify):
    start=perf_counter()
    ref=digest(FIT/"frozen.json")
    base=a.restore()
    models=restore()
    early,joint=examples("diagnostic")
    decisions={}
    for name,(trees,cut) in models.items():
        scores=estimates(trees,joint)
        decisions[name]=apply(scores,cut)
        if not np.array_equal(decisions[name],-apply(estimates(trees,joint[:,:,:,::-1]),cut)):
            raise ValueError("Orientation bias")
    report={}
    for i,tag in enumerate(ENV):
        old=a.compare(base,early[:,i])
        current={**old,**{k:v[:,i] for k,v in decisions.items()}}
        stats=grade(current)
        report[tag]=dict(stats=stats,rows=[dict(seed=seed,votes={k:v[j].tolist() for k,v in current.items()})
                                 for j,seed in enumerate(SPLITS["diagnostic"])])
        print(tag,{k:stats[k] for k in ("z21","radial_guard",*ARMS)},flush=True)
    path=HERE/"report.json"
    if ref!=digest(FIT/"frozen.json"):
        raise ValueError("Changed candidate")
    if verify:
        earlier=load(path)
        if earlier["ref"]!=ref or earlier["report"]!=report:
            raise ValueError("Results changed")
    else:
        write(path,dict(ref=ref,report=report,elapsed_s=perf_counter()-start,peak_bytes=memory(),
                        generated_only=True,commercial_release=False))


if __name__=="__main__":
    cv.setNumThreads(1)
    if sys.argv[1:]==["--verify"]:
        evaluate(True)
    elif not sys.argv[1:]:
        fit()
        evaluate(False)
    else:
        raise ValueError("Generated only")
