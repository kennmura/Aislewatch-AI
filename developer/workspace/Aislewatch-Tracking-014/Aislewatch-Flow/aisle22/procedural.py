"""D22 randomized product localization. No crop, data path or weight import for these two fits."""
from pathlib import Path
import time,sys
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from aisle18 import locator as loc
from aisle18.replay import RUNS,write,digest,load,memory
from aisle19 import shape,quality,motion

HERE=RUNS/"procedural22"


def config():
    groups=[*loc.FAMILIES.values(),*shape.FAMILIES.values(),*quality.GROUPS.values(),*motion.GROUPS.values()]
    seeds=sum(groups,[])
    if len(set(seeds))!=len(seeds):
        raise ValueError("Overlapping training and evaluation families")
    return dict(source=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),generated_inputs_only=True,
                generator=digest(shape.HERE/"pilot_train.py"),locator=digest(Path(loc.__file__)),
                geometry=digest(Path(shape.__file__)),forest=digest(Path(quality.__file__)),
                motion=digest(Path(motion.__file__)),engine=digest(shape.HERE.parent/"edge/pilot_features.py"),
                numpy=np.__version__,torch=str(torch.__version__),cv=loc.cv.__version__,sklearn=loc.sklearn.__version__,
                locator_groups=loc.FAMILIES,geometry_groups=shape.FAMILIES,seed=shape.SEED,
                recordings=[],commercial_release=False)


def deny_archive(*a,**kw):
    raise ValueError("No source crop access")


def locator(folder):
    start=time.perf_counter()
    x,y=loc.samples("train")
    vx,vy=loc.samples("validation")
    cx,cy=loc.samples("calibration")
    model=loc.ExtraTreesClassifier(n_estimators=48,max_depth=11,min_samples_leaf=6,
          random_state=18181,class_weight="balanced",n_jobs=1).fit(x,y)
    bank={}
    loc.export(model,"patch",bank)
    v=loc.infer(bank["patch"],vx)[:,1]
    c=loc.infer(bank["patch"],cx)[:,1]
    for a,b in ((v,vx),(c,cx)):
        if np.max(np.abs(a-model.predict_proba(b)[:,1]))>1e-4:
            raise ValueError("Export changed predictions")
    cut=loc.operating_point(cy,c)
    bank["cutoff"]=np.array(cut)
    np.savez_compressed(folder/"locator.npz",**bank)
    result=dict(seed=18181,train_crops=0,images=[1200,300,300],patches=[len(y),len(vy),len(cy)],
                validation=loc.operating_metrics(vy,v>=.5),calibration=loc.operating_metrics(cy,c>=cut),
                cutoff=cut,weights=digest(folder/"locator.npz"),elapsed_s=time.perf_counter()-start,
                peak_bytes=memory())
    write(folder/"locator.json",result)
    print("Locator",result,flush=True)


def geometry(folder):
    start=time.perf_counter()
    x,y=shape.batch("train")
    vx,vy=shape.batch("validation")
    constant=np.median(y,axis=0)
    net=shape.model()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    loss=nn.SmoothL1Loss(beta=.12)
    target=torch.from_numpy(y)
    history=[]
    for epoch in range(12):
        net.train()
        for ix in torch.randperm(len(y)).split(96):
            opt.zero_grad(set_to_none=True)
            cost=loss(net(x[ix]),target[ix])
            cost.backward()
            opt.step()
        net.eval()
        history.append(shape.measure(vy,shape.predict(net,vx)))
        print("epoch",epoch+1,history[-1],flush=True)
    cx,cy=shape.batch("calibration")
    predicted=shape.predict(net,cx)
    grid=[dict(alpha=a,**shape.measure(cy,predicted*a)) for a in (0,.25,.50,.75,1.)]
    alpha=max(grid,key=lambda v:v["mean"])["alpha"]
    np.savez_compressed(folder/"weights.npz",**{k:v.numpy() for k,v in net.state_dict().items()})
    report=dict(inputs=config(),source_hashes=[],train_examples=len(y),history=history,
                constant=constant.tolist(),alpha=alpha,calibration=grid,weights=digest(folder/"weights.npz"),
                locator=digest(folder/"locator.json"),elapsed_s=time.perf_counter()-start,
                peak_bytes=memory(),research_only=True)
    write(folder/"fit.json",report)
    restored,scale,_=restore(folder)
    if not torch.equal(net(vx[:8]),restored(vx[:8])):
        raise ValueError("Geometry export drift")
    dx,dy=shape.batch("diagnostic")
    test=dict(none=shape.measure(dy,np.zeros_like(dy)),constant=shape.measure(dy,constant),
              learned=shape.measure(dy,shape.predict(restored,dx)*scale))
    write(folder/"diagnostic.json",dict(fit=digest(folder/"fit.json"),results=test))
    print("Frozen geometry",scale,test,flush=True)


def restore(folder):
    report=load(folder/"fit.json")
    if (report["inputs"]!=config() or report["source_hashes"]!=[] or
            report["weights"]!=digest(folder/"weights.npz") or report["locator"]!=digest(folder/"locator.json")
            or report["alpha"]!=max(report["calibration"],key=lambda a:a["mean"])["alpha"]
            or load(folder/"locator.json")["weights"]!=digest(folder/"locator.npz")):
        raise ValueError("Changed model")
    net=shape.model()
    with np.load(folder/"weights.npz",allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval(),report["alpha"],np.asarray(report["constant"])


def policy_stamp(folder):
    with patch.object(shape,"stamp",config):
        return quality.stamp(folder)


def train(target):
    shape.setup()
    target.mkdir(exist_ok=False)
    before=config()
    write(target/"start.json",before)
    with patch.object(shape,"real_crops",deny_archive),patch.object(loc,"real_crops",deny_archive):
        locator(target)
        geometry(target)
    if config()!=before:
        raise ValueError("Changed inputs")


def policy(models,folder,target):
    with patch.object(shape,"stamp",config),patch.object(shape,"restore",restore),patch.object(
         shape,"real_crops",deny_archive),patch.object(loc,"real_crops",deny_archive):
        quality.fit(models,folder,target)
    if load(target/"freeze.json")!=policy_stamp(folder):
        raise ValueError("Policy drift")


if __name__=="__main__":
    {"train":train,"policy":policy}[sys.argv[1]](*map(Path,sys.argv[2:]))
