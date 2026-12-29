"""Offline package box regression. No inference from identities, filenames, or ground truth."""
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
import cv2 as cv
import numpy as np
import torch
from torch import nn
from tools.pilot_train import HERE, real_crops, pattern
from aisle18.replay import RUNS, digest, load, write, memory

STUDY = RUNS / "shape19"
FAMILIES = dict(train=list(range(19001,19013)), validation=[19013,19014,19015],
                calibration=[19016,19017,19018], diagnostic=[19019,19020,19021])
SEED = 19019
SIDE = 48
EXTENT = 3
PLAN = "PROTOCOL.md"
LEGACY = "7163b961a30ba7af87086fb89e06e49dde47a2266b65ce05f781aaa4a334d251"


def setup():
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)


def stamp():
    return dict(protocol=digest(STUDY/PLAN), module=digest(Path(__file__)),
                plan=digest(HERE/"pilot_plan.json"), labels=digest(HERE/"pilot_boxes.csv"),
                generator=digest(HERE/"pilot_train.py"), archive=LEGACY,
                versions=[cv.__version__,np.__version__,str(torch.__version__)],
                families=FAMILIES, random_seed=SEED)


def patch(image,box):
    """Return the neighborhood in a fixed coordinate system for the current estimate."""
    x,y,r,b = box
    w,h = r-x,b-y
    if not np.isfinite(box).all() or min(w,h)<=0:
        raise ValueError("Invalid observed rectangle")
    sx,sy = SIDE/(EXTENT*w),SIDE/(EXTENT*h)
    m = np.array([[sx,0,SIDE/2-sx*(x+w/2)],[0,sy,SIDE/2-sy*(y+h/2)]])
    return cv.warpAffine(image,m,(SIDE,SIDE),borderMode=cv.BORDER_REPLICATE)


def example(r,site,real):
    color = lambda:tuple(map(int,r.integers(12,243,3)))
    bg = np.full((108,108,3),color(),np.uint8)
    if r.random()<.65:
        for _ in range(r.integers(1,7)):
            x,y = map(int,r.integers(0,80,2))
            bg[y:y+28,x:x+28] = cv.resize(pattern(r,1,site),(28,28))
    if r.random()<.6:
        y = int(r.integers(0,95))
        cv.line(bg,(0,y),(108,y),color(),int(r.integers(2,10)))
    arm = color()
    x,y = map(int,r.integers(43,66,2))
    if r.random()<.8:
        u,v = map(int,r.integers(0,109,2))
        cv.line(bg,(x,y),(u,108 if r.random()<.8 else v),arm,int(r.integers(10,27)))
        cv.ellipse(bg,(x,y),(15,17),15,0,360,arm,-1)
    w,h = map(int,r.integers(15,45,2))
    if real and r.random()<.5:
        src = real[r.integers(len(real))]
    else:
        src = pattern(r,1,site)
    rot = cv.getRotationMatrix2D((w/2,h/2),float(r.uniform(-90,90)),1.)
    rot[:,2] += (x-w/2,y-h/2)
    mask = cv.warpAffine(np.full((h,w),255,np.uint8),rot,(108,108))>=128
    target = cv.warpAffine(cv.resize(src,(w,h)),rot,(108,108))
    bg[mask] = target[mask]
    a,b,dx,dy = cv.boundingRect(mask.astype(np.uint8))
    if r.random()<.65:
        cv.circle(bg,(x+int(r.choice([-1,1]))*dx//2,y+int(r.uniform(-.4,.4)*dy)),
                  int(r.integers(3,11)),arm,-1)
    if r.random()<.45:
        bg = cv.GaussianBlur(bg,(5,5),r.uniform(.4,2))
    bg = cv.convertScaleAbs(bg,alpha=r.uniform(.68,1.25),beta=r.uniform(-15,15))
    # A tracker often maintains the old orientation or follows only a corner.
    size = np.array([dx,dy],float)
    if r.random()<.5:
        base = np.repeat(np.sqrt(dx*dy),2)
    else:
        base = size
    scale = np.clip(np.exp(r.normal(-.08,.29,2)),.48,2.0)
    estimated = base*scale
    shift = r.normal(0,.16,2).clip(-.45,.45)*size
    origin = (a,b)+size/2+shift-estimated/2
    truth = np.r_[-shift/estimated,np.log(size/estimated)]
    return patch(bg,np.r_[origin,origin+estimated]),truth


def batch(split,real=()):
    if real and split!="train":
        raise ValueError("Training-only crops")
    families = sum(FAMILIES.values(),[])
    if len(set(families))!=len(families):
        raise ValueError("Split overlap")
    items = []
    for site in FAMILIES[split]:
        r = np.random.default_rng(site)
        items.extend(example(r,site,real) for _ in range(600))
    images,y = zip(*items)
    return tensor(images),np.asarray(y,np.float32)


def tensor(images):
    return torch.from_numpy(np.asarray(images)).permute(0,3,1,2).float()/127.5-1


def model():
    layers = []
    for i,j in ((3,16),(16,24),(24,32),(32,48)):
        layers.extend([nn.Conv2d(i,j,3,padding=1,stride=2,bias=False),nn.BatchNorm2d(j),nn.SiLU()])
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(48*3*3,96),nn.SiLU(),nn.Linear(96,4))


def xyxy(d):
    half = np.exp(d[...,2:])/2
    return np.concatenate((d[...,:2]-half,d[...,:2]+half),axis=-1)


def measure(y,d):
    a,b = xyxy(y),xyxy(np.broadcast_to(d,y.shape))
    wh = np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2]))
    both = wh.prod(1)
    area = lambda v:(v[:,2:]-v[:,:2]).prod(1)
    q = both/(area(a)+area(b)-both)
    return dict(n=len(y), mean=float(q.mean()), median=float(np.median(q)),
                iou30=int((q>=.30).sum()), iou50=int((q>=.50).sum()), iou75=int((q>=.75).sum()))


@torch.inference_mode()
def predict(net,x):
    return torch.cat([net(u) for u in x.split(128)]).numpy()


def fit(archive,out):
    start = time.perf_counter()
    setup()
    out.mkdir(parents=True,exist_ok=False)
    receipt = stamp()
    plan = load(HERE/"pilot_plan.json")
    if plan["real"]["archive_sha256"]!=LEGACY:
        raise ValueError("Unexpected training inputs")
    with TemporaryDirectory() as tmp:
        crops = real_crops(archive,plan,Path(tmp))
    bank = [patch for k,patch,_,_ in crops if k==1]
    sources = sorted({s for k,_,s,_ in crops if k==1})
    if len(bank)!=23 or len(sources)!=8:
        raise ValueError("Unexpected training inventory")
    x,y = batch("train",bank)
    vx,vy = batch("validation")
    constant = np.median(y,axis=0)
    net = model()
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    target = torch.from_numpy(y)
    loss = nn.SmoothL1Loss(beta=.12)
    history = []
    for epoch in range(12):
        net.train()
        for ix in torch.randperm(len(y)).split(96):
            opt.zero_grad(set_to_none=True)
            cost = loss(net(x[ix]),target[ix])
            cost.backward()
            opt.step()
        net.eval()
        history.append(measure(vy,predict(net,vx)))
        print("epoch",epoch+1,history[-1],flush=True)
    cx,cy = batch("calibration")
    corrections = predict(net,cx)
    grid = [dict(alpha=a,**measure(cy,corrections*a)) for a in (0,.25,.50,.75,1.)]
    alpha = max(grid,key=lambda row:row["mean"])["alpha"]
    dx,dy = batch("diagnostic")
    results = {}
    for key,p,t in (("validation",vx,vy),("diagnostic",dx,dy)):
        results[key] = dict(none=measure(t,np.zeros_like(t)),constant=measure(t,constant),
                            learned=measure(t,predict(net,p)*alpha))
    if stamp()!=receipt:
        raise ValueError("Training inputs changed")
    np.savez_compressed(out/"weights.npz",**{k:t.numpy() for k,t in net.state_dict().items()})
    report = dict(inputs=receipt,source_hashes=sources,train_examples=len(y),history=history,
                  constant=constant.tolist(),alpha=alpha,calibration=grid,generated_only=results,
                  elapsed_s=time.perf_counter()-start,peak_bytes=memory(),
                  weights=digest(out/"weights.npz"),status="NO-GO",research_only=True)
    write(out/"fit.json",report)
    print(alpha,results,report["elapsed_s"],report["peak_bytes"])


def restore(folder):
    receipt = load(folder/"fit.json")
    if (stamp()!=receipt["inputs"] or receipt["weights"]!=digest(folder/"weights.npz") or
        max(receipt["calibration"],key=lambda row:row["mean"])["alpha"]!=receipt["alpha"]):
        raise ValueError("Stale fit")
    net = model()
    with np.load(folder/"weights.npz",allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval(),receipt["alpha"],np.array(receipt["constant"])


if __name__=="__main__":
    fit(*map(Path,sys.argv[1:]))
