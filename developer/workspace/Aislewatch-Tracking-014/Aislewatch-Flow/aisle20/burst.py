"""Y20. Product patch compatibility on independent generated short bursts."""
from pathlib import Path
import sys,time
import numpy as np
import cv2 as cv
import torch
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from aisle16.follow import hist
from aisle18.replay import RUNS,digest,write,load,memory
from aisle19.quality import export,predict
from . import texture as x


HERE=RUNS/"burst20"
GROUPS=dict(train=range(51000,53000),validation=range(53000,53500),
            calibration=range(53500,54250),diagnostic=range(54250,55000))
COLUMNS=24
FIT=x.HERE/"fit"


def indices(first,last):
    a,b=round(first*10),round(last*10)
    if b-a<5:
        return None
    return [a,a+1,a+2],[b,b-1,b-2]


def views(r,img):
    base=x.capture(r,img)
    out=[base]
    angle=float(r.uniform(-28,28))
    drift=r.normal(0,1.6,2)
    for k in (1,2):
        rot=cv.getRotationMatrix2D((15.5,15.5),k*angle,float(r.uniform(.88,1.16)))
        rot[:,2]+=k*drift
        view=cv.warpAffine(base,rot,(32,32),borderMode=cv.BORDER_REPLICATE)
        if r.random()<.65:
            x0,y0=int(r.choice([0,31])),int(r.integers(0,32))
            cv.circle(view,(x0,y0),int(r.integers(6,12)),tuple(map(int,r.integers(25,235,3))),-1)
        small=int(r.integers(15,32))
        out.append(cv.resize(cv.resize(view,(small,small)),(32,32)))
    return np.stack(out)


def triad(i):
    r=np.random.default_rng(i)
    p=r.integers(15,245,(5,3))
    a=x.surface(r,p)
    b=x.surface(r,p if i%2 else r.integers(15,245,(5,3)))
    return np.stack((views(r,a),views(r,a),views(r,b)))


@torch.no_grad()
def inputs(net,data):
    if data.shape[1:]!=(3,3,32,32,3) or data.dtype!=np.uint8:
        raise ValueError("Missing burst")
    flat=data.reshape(-1,32,32,3)
    chips=torch.from_numpy(flat).permute(0,3,1,2)
    feature=torch.cat([net(a.float()/127.5-1.) for a in chips.split(96)]).numpy()
    hs=np.stack([hist(a) for a in flat])
    rgb=flat.reshape(len(flat),16,2,16,2,3).mean((2,4)).reshape(len(flat),-1)
    rgb=rgb-rgb.mean(1,keepdims=True)
    rgb=rgb/np.maximum(1e-8,np.linalg.norm(rgb,axis=1,keepdims=True))
    mean=flat.mean((1,2))/255.
    stats=[]
    for kind,values in enumerate((feature,hs,rgb,mean)):
        v=values.reshape(len(data),3,3,-1)
        a,b=v[:,:1,:,None,:],v[:,1:,None,:,:]
        if kind==1:
            pairs=np.minimum(a,b).sum(-1)
        elif kind==3:
            pairs=1-np.linalg.norm(a-b,axis=-1)
        else:
            pairs=(a*b).sum(-1)
        f=pairs.reshape(len(data),2,9)
        stats.extend([f[:,:,0],f.max(2),f.mean(2),f.min(2),f.std(2),np.median(f,2)])
    return np.stack(stats,axis=-1).astype("f")


def features(net,split):
    ids=GROUPS[split]
    return np.concatenate([inputs(net,np.array([triad(i) for i in ids[n:n+64]]))
                           for n in range(0,len(ids),64)])


def scores(trees,v):
    return dict(single=v[:,:,0].astype(float),mean=v[:,:,2].astype(float),
                histogram=v[:,:,8].astype(float),ensemble=predict(trees,v.reshape(-1,COLUMNS)).reshape(-1,2))


def limit(v):
    return max(x.operating(block[:,1]) for block in (v,v[::2],v[1::2]))


def stamp():
    return dict(plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),source=digest(FIT/"frozen.json"),
                groups={k:[v.start,v.stop] for k,v in GROUPS.items()},sklearn=sklearn.__version__,
                research_only=True)


def restore(out):
    info=load(out/"frozen.json")
    if info["stamp"]!=stamp() or info["forest"]!=digest(out/"trees.npz"):
        raise ValueError("Changed model")
    with np.load(out/"trees.npz",allow_pickle=False) as src:
        trees=dict(src)
    return trees,info["cut"]


def train(out):
    x.setup()
    net,_=x.restore(FIT)
    data=stamp()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"settings.json",data)
    start=time.perf_counter()
    train,val=(features(net,k) for k in ["train","validation"])
    y=np.tile([1,0],len(train))
    record={}
    best=-1
    for depth in (4,7,10):
        model=ExtraTreesRegressor(n_estimators=64,max_depth=depth,random_state=11420,min_samples_leaf=6,n_jobs=1)
        model.fit(train.reshape(-1,COLUMNS),y)
        trees=export(model)
        pred=scores(trees,val)["ensemble"]
        if not np.allclose(pred.ravel(),model.predict(val.reshape(-1,COLUMNS)),rtol=0,atol=1e-10):
            raise ValueError("Unstable forest export")
        rank=int((pred[:,0]>pred[:,1]).sum())
        record[str(depth)]=rank
        if rank>best:
            selected=depth
            best=rank
            chosen=trees
        print(depth,rank,flush=True)
    cal=scores(chosen,features(net,"calibration"))
    cut={method:limit(v) for method,v in cal.items()}
    np.savez_compressed(out/"trees.npz",**chosen)
    write(out/"frozen.json",dict(stamp=data,cut=cut,validation=record,depth=selected,
          calibration={k:x.summarize(v,cut[k]) for k,v in cal.items()},forest=digest(out/"trees.npz")))
    forest,cut=restore(out)
    result=scores(forest,features(net,"diagnostic"))
    report={k:dict(overall=x.summarize(v,cut[k]),ordinary=x.summarize(v[::2],cut[k]),
                   similar=x.summarize(v[1::2],cut[k])) for k,v in result.items()}
    write(out/"diagnostic.json",dict(freeze=digest(out/"frozen.json"),result=report,elapsed_s=time.perf_counter()-start,
                                peak_bytes=memory(),research_only=True))
    print(report)


if __name__=="__main__":
    train(Path(sys.argv[1]))
