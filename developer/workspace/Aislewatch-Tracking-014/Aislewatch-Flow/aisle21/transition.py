"""Z21 local transition analysis on different procedural families. No camera or file input."""
from pathlib import Path
import time,sys
import cv2 as cv
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from aisle16.follow import hist
from aisle18.replay import RUNS,digest,write,load,memory
from aisle19.quality import export,predict
from aisle20 import texture,burst

HERE=RUNS/"transition21"
SPLIT={"train":range(61000,62600),"validation":range(62600,63000),
       "calibration":range(63000,63600),"diagnostic":range(63600,64200)}
SIZE=14


def views(seed):
    rng=np.random.default_rng(seed)
    colors=lambda:rng.integers(15,245,(5,3))
    palette=colors()
    first=texture.surface(rng,palette)
    second=texture.surface(rng,palette if seed%2 else colors())
    surfaces=(first,second)
    count=int(rng.integers(4,26))
    switch=int(rng.integers(1,count))
    angle=rng.uniform(-180,180)
    speed=rng.uniform(-13,13)
    scale=rng.uniform(.45,.78)
    shade=rng.uniform(25,230,3)
    hand=tuple(map(int,rng.integers(40,225,3)))
    corner=int(rng.choice([0,31]))
    y=rng.uniform(3,28)
    out=[]
    for i in range(count):
        bg=np.uint8(np.clip(shade+rng.normal(0,10,(32,32,3)),0,255))
        m=cv.getRotationMatrix2D((19.5,24.5),angle+i*speed+rng.uniform(-6,6),scale*rng.uniform(.9,1.1))
        m[:,2]+=np.array([15.5,15.5])+rng.normal(0,1.8,2)-np.array([19.5,24.5])
        radius=int(rng.integers(1,11))
        pos=(corner,round(y+rng.uniform(-6,6)))
        detail=int(rng.integers(17,33))
        def capture(obj):
            im=cv.warpAffine(obj,m,(32,32),dst=bg.copy(),borderMode=cv.BORDER_TRANSPARENT)
            cv.circle(im,pos,radius,hand,-1)
            return cv.resize(cv.resize(im,(detail,detail)),(32,32))
        out.append((capture(first),capture(second)))
    return out,switch


def pair(a,b):
    if a.shape!=(32,32,3) or b.shape!=a.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError("Invalid observation")
    v=[]
    for lo in (6,0):
        x,y=a[lo:32-lo,lo:32-lo],b[lo:32-lo,lo:32-lo]
        delta=cv.absdiff(x,y).astype(np.float32)/255.
        v.extend((np.minimum(hist(x),hist(y)).sum(),delta.mean(),delta.std(),
                  np.linalg.norm(x.mean((0,1))-y.mean((0,1)))/255.,
                  np.linalg.norm(x.std((0,1))-y.std((0,1)))/255.))
    for x,y in ((a,b),(b,a)):
        res=cv.matchTemplate(y,x[6:26,6:26],cv.TM_CCOEFF_NORMED)
        v.extend((res.max(),res.std()))
    result=np.asarray(v,np.float32)
    if result.shape!=(SIZE,) or not np.isfinite(result).all():
        raise ValueError("Missing features")
    return result


def family(seed):
    im,n=views(seed)
    good=np.array([pair(a[0],b[0]) for a,b in zip(im,im[1:])])
    bad=np.array([pair(im[i-1][0 if i<=n else 1],im[i][1]) for i in range(n,len(im))])
    return good,np.concatenate((good[:n-1],bad)),n-1


def matrix(group):
    items=[]
    lens=[]
    labels=[]
    for seed in SPLIT[group]:
        good,bad,where=family(seed)
        if group=="train":
            items.extend([good[where],bad[where]])
            labels.extend([1.,0.])
        else:
            items.extend(good)
            items.extend(bad)
            lens.extend([len(good),len(bad)])
    x=np.stack(items)
    return (x,np.array(labels)) if labels else (x,np.r_[0,np.cumsum(lens)[:-1]])


def paths(trees,x,starts):
    if not len(starts) or starts[0]!=0 or starts[-1]>=len(x) or np.any(np.diff(starts)<=0):
        raise ValueError("Empty sequence")
    raw=dict(color=x[:,0].astype(float),aligned=np.minimum(x[:,10],x[:,12]).astype(float),
             learned=predict(trees,x))
    return {k:np.minimum.reduceat(v,starts) for k,v in raw.items()}


def grouped(trees,data):
    return {k:v.reshape(-1,2) for k,v in paths(trees,*data).items()}


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),dependencies={
        m.__name__:digest(Path(m.__file__)) for m in (texture,burst,sys.modules[export.__module__],
                                                        sys.modules[hist.__module__])},
        split={k:[v.start,v.stop] for k,v in SPLIT.items()},sklearn=sklearn.__version__,
        numpy=np.__version__,cv=cv.__version__,generated_only=True,commercial_release=False)


def restore(folder):
    info=load(folder/"frozen.json")
    if info["stamp"]!=stamp() or digest(folder/"trees.npz")!=info["model"]:
        raise ValueError("Unknown transition model")
    with np.load(folder/"trees.npz",allow_pickle=False) as src:
        trees=dict(src)
    return trees,info["cut"]


def summarize(values,cut):
    return {k:{tag:texture.summarize(a,cut[k]) for tag,a in (
        ("all",v),("different_palette",v[::2]),("similar_palette",v[1::2]))} for k,v in values.items()}


def train(folder):
    cv.setNumThreads(1)
    start=time.perf_counter()
    folder.mkdir(exist_ok=False)
    base=stamp()
    write(folder/"start.json",base)
    x,y=matrix("train")
    print("Local examples",x.shape,flush=True)
    val=matrix("validation")
    ranking={}
    best=-1
    for depth in (4,7,10):
        forest=ExtraTreesRegressor(n_estimators=64,max_depth=depth,min_samples_leaf=6,n_jobs=1,random_state=71283)
        forest.fit(x,y)
        trees=export(forest)
        if not np.allclose(forest.predict(val[0]),predict(trees,val[0]),atol=1e-10,rtol=0):
            raise ValueError("Export mismatch")
        result=grouped(trees,val)["learned"]
        ranked=int((result[:,0]>result[:,1]).sum())
        ranking[str(depth)]=ranked
        if ranked>best:
            best=ranked
            chosen=depth
            selected=trees
    print("Selected",chosen,ranking,flush=True)
    cal=grouped(selected,matrix("calibration"))
    cut={k:burst.limit(v) for k,v in cal.items()}
    if stamp()!=base:
        raise ValueError("Training inputs changed")
    np.savez_compressed(folder/"trees.npz",**selected)
    write(folder/"frozen.json",dict(stamp=base,model=digest(folder/"trees.npz"),cut=cut,
           validation=ranking,depth=chosen,calibration=summarize(cal,cut)))
    print("Frozen",cut,flush=True)
    trees,thresholds=restore(folder)
    data=matrix("diagnostic")
    report=summarize(grouped(trees,data),thresholds)
    write(folder/"diagnostic.json",dict(freeze=digest(folder/"frozen.json"),results=report,
          peak_bytes=memory(),elapsed_s=time.perf_counter()-start,generated_only=True,commercial_release=False))
    print(report)


if __name__=="__main__":
    train(Path(sys.argv[1]))
