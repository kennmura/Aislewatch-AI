"""X20 product-only metric research, fitted entirely from procedural product families."""
from pathlib import Path
import math,time,sys
from copy import deepcopy
import numpy as np
import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F
from aisle16.follow import hist
from aisle18.replay import RUNS,write,digest,load,memory


HERE=RUNS/"texture20"
GROUPS=dict(train=range(41000,45000),validation=range(45000,45500),
            calibration=range(45500,46250),diagnostic=range(46250,47000))
SEED=61442


def setup():
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)


def surface(r,palette):
    im=np.full((50,40,3),palette[0],np.uint8)
    c=lambda i:tuple(map(int,palette[i]))
    cv.rectangle(im,(2,2),(37,47),c(1),2)
    for i in range(8):
        x,y=map(int,r.integers((0,0),(32,39)))
        u,v=map(int,r.integers(3,20,2))
        if r.random()<.5:
            cv.ellipse(im,(x,y),(u,v),float(r.uniform(0,90)),0,360,c(1+i%3),-1)
        else:
            cv.rectangle(im,(x,y),(x+u,y+v),c(1+i%3),-1)
    for i in range(3):
        y=int(r.integers(6,44))
        cv.line(im,(7,y),(int(r.integers(20,35)),y),c(4),int(r.integers(1,3)))
    return im


def capture(r,src):
    color=lambda:tuple(map(int,r.integers(15,235,3)))
    bg=np.full((32,32,3),color(),np.uint8)
    cv.line(bg,(0,int(r.integers(32))),(31,int(r.integers(32))),color(),9)
    m=cv.getRotationMatrix2D((19.5,24.5),float(r.uniform(-180,180)),float(r.uniform(.47,.8)))
    m[:,:2]=m[:,:2]@np.diag([r.uniform(.76,1.18),1.])
    m[:,2]=np.array([15.5,15.5])+r.normal(0,2,2)-m[:,:2]@np.array([19.5,24.5])
    out=cv.warpAffine(src,m,(32,32),dst=bg,borderMode=cv.BORDER_TRANSPARENT)
    if r.random()<.72:
        cv.circle(out,(int(r.choice([1,30])),int(r.integers(1,31))),int(r.integers(5,13)),color(),-1)
    if r.random()<.48:
        out=cv.GaussianBlur(out,(5,5),float(r.uniform(.4,1.45)))
    return np.clip(out.astype(float)*r.uniform(.78,1.18)+r.normal(0,6,3),0,255).astype(np.uint8)


def sample(i):
    r=np.random.default_rng(i)
    palette=r.integers(15,245,(5,3))
    a=surface(r,palette)
    b=surface(r,palette if i%2 else r.integers(15,245,(5,3)))
    return np.stack((capture(r,a),capture(r,a),capture(r,b)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.BatchNorm2d(24),nn.SiLU(),
             nn.Conv2d(24,40,3,2,1),nn.BatchNorm2d(40),nn.SiLU(),
             nn.Conv2d(40,64,3,2,1),nn.BatchNorm2d(64),nn.SiLU(),
             nn.Conv2d(64,64,3,1,1),nn.BatchNorm2d(64),nn.SiLU(),
             nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,48))

    def forward(self,x):
        return F.normalize(self.model(x),dim=1)


def cosine(net,b):
    images=torch.from_numpy(b.reshape(-1,32,32,3)).permute(0,3,1,2).float()/127.5-1.
    features=net(images).reshape(len(b),3,-1)
    return (features[:,0:1]*features[:,1:]).sum(2)


@torch.no_grad()
def learned(net,data):
    net.eval()
    return torch.cat([cosine(net,data[i:i+64]) for i in range(0,len(data),64)]).numpy().astype(float)


def scores(net,data):
    h,c=[],[]
    for triple in data:
        a,b,d=[hist(x) for x in triple]
        h.append([np.minimum(a,y).sum() for y in (b,d)])
        a,b,d=[cv.resize(x,(16,16),interpolation=cv.INTER_AREA) for x in triple]
        c.append([cv.matchTemplate(a,y,cv.TM_CCOEFF_NORMED)[0,0] for y in (b,d)])
    return dict(learned=learned(net,data),hist=np.array(h,float),correlation=np.array(c,float))


def operating(negative):
    if not len(negative) or not np.isfinite(negative).all():
        raise ValueError("Unusable negative scores")
    return float(np.nextafter(float(sorted(negative,reverse=True)[(len(negative)-1)//20]),np.inf))


def summarize(values,cut):
    if not np.isfinite(values).all():
        raise ValueError("Invalid score")
    return dict(n=len(values),retained=int((values[:,0]>=cut).sum()),incorrect=int((values[:,1]>=cut).sum()),
                ranked=int((values[:,0]>values[:,1]).sum()))


def stamp():
    return dict(plan=digest(HERE/"PLAN.md"),code=digest(Path(__file__)),seed=SEED,
                families={k:[v.start,v.stop] for k,v in GROUPS.items()},
                torch=str(torch.__version__),numpy=np.__version__,opencv=cv.__version__,
                research_only=True,training="generated products only")


def restore(out):
    data=load(out/"frozen.json")
    if data["settings"]!=stamp() or data["weights"]!=digest(out/"weights.npz"):
        raise ValueError("Changed X20 model")
    model=Encoder()
    with np.load(out/"weights.npz",allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(v) for k,v in z.items()},strict=True)
    return model.eval(),data["cut"]


def train(out):
    setup()
    receipt=stamp()
    start=time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    write(out/"settings.json",receipt)
    make=lambda split:np.array([sample(i) for i in GROUPS[split]])
    train,val=make("train"),make("validation")
    rng=np.random.default_rng(SEED)
    net=Encoder()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=-1
    log=[]
    for epoch in range(12):
        net.train()
        order=rng.permutation(len(train))
        for i in range(0,len(train),64):
            pair=cosine(net,train[order[i:i+64]])
            loss=F.softplus((pair[:,1]-pair[:,0]+.12)*8).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v=learned(net,val)
        rank=int((v[:,0]>v[:,1]).sum())
        log.append(rank)
        if rank>best:
            chosen=epoch
            best=rank
            state=deepcopy(net.state_dict())
        print(epoch,rank,flush=True)
    net.load_state_dict(state)
    cal=scores(net,make("calibration"))
    cut={k:operating(v[:,1]) for k,v in cal.items()}
    np.savez_compressed(out/"weights.npz",**{k:v.numpy() for k,v in state.items()})
    write(out/"frozen.json",dict(settings=receipt,weights=digest(out/"weights.npz"),epoch=chosen,
             validation_rank=log,cut=cut,calibration={k:summarize(v,cut[k]) for k,v in cal.items()}))
    model,thresholds=restore(out)
    diag=scores(model,make("diagnostic"))
    report={k:dict(overall=summarize(v,thresholds[k]),ordinary=summarize(v[::2],thresholds[k]),
                   shared_palette=summarize(v[1::2],thresholds[k]),
                   identical_ambiguity_accepted=int((v[:,0]>=thresholds[k]).sum())) for k,v in diag.items()}
    if stamp()!=receipt:
        raise ValueError("Settings changed")
    write(out/"diagnostic.json",dict(result=report,freeze=digest(out/"frozen.json"),
          elapsed_s=time.perf_counter()-start,peak_bytes=memory(),research_only=True))
    print(report)


if __name__=="__main__":
    train(Path(sys.argv[1]))
