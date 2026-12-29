"""Training and generated control measurements. No MERL inputs."""
import json
import time
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import cv2 as cv
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import sklearn
from tools.pilot_train import real_crops,pattern,HERE
from aisle17.temporal import operating_metrics
from aisle17.temporal_train import operating_point
from aisle17.temporal_eval import digest,write
from . import describe,probability,transition

FAMILIES = dict(train=list(range(18601,18609)),validation=[18620,18621,18622],
                calibration=[18630,18631,18632])


def shot(r,arm,product):
    base = np.clip(r.uniform(30,190)+r.normal(0,15,(22,28,3)),0,255).astype("uint8")
    center = int(r.integers(10,18))
    image = base.copy()
    color = tuple(map(int,arm))
    width = int(r.integers(8,19))
    cv.line(image,(center,width//2),(center+int(r.integers(-9,10)),25),color,width)
    for i in range(-2,3):
        offset = center+i*width//5
        tint = tuple(map(int,np.clip(arm*r.uniform(.8,1.22),0,255)))
        cv.line(image,(offset,int(r.integers(1,5))),(offset,11),tint,3)
    if product is not None:
        w,h = map(int,r.integers(10,26,2))
        scaled = cv.resize(product,(w,h))
        mat = cv.getRotationMatrix2D((w/2,h/2),float(r.uniform(-45,45)),1.)
        mat[:,2]+=np.array([center-w/2,float(r.uniform(-4,3))])
        sticker = cv.warpAffine(scaled,mat,(28,22))
        active = cv.warpAffine(np.full((h,w),255,np.uint8),mat,(28,22))>125
        image[active] = sticker[active]
        if r.random()<.75:
            cv.circle(image,(max(0,center-w//2),int(r.integers(6,19))),int(r.integers(2,7)),color,-1)
    image = cv.GaussianBlur(image,(5,5),float(r.uniform(.25,1.65)))
    image = cv.convertScaleAbs(image,alpha=float(r.uniform(.87,1.14)),beta=float(r.uniform(-8,8)))
    mask = cv.GaussianBlur(cv.absdiff(base,image),(3,3),0).max(2)>30
    return describe(image,mask)


def produce(split,products=()):
    if products and split!="train":
        raise ValueError("Training crops outside fit")
    rows,truth = [],[]
    for site in FAMILIES[split]:
        r = np.random.default_rng(site)
        for i in range(100):
            arm = np.clip(r.uniform(60,205)*r.uniform(.6,1.23,3),10,242)
            item = products[int(r.integers(len(products)))] if products and r.random()<.5 else pattern(r,1,site)
            pair = [(False,True),(True,True),(True,False),(False,False)][i%4]
            rows.append([[shot(r,arm,item if held else None) for _ in range(3)] for held in pair])
            truth.append(pair)
    return np.array(rows),np.array(truth,dtype=int)


def main(archive,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    start = time.perf_counter()
    plan = json.loads((HERE/"pilot_plan.json").read_text())
    with TemporaryDirectory() as td:
        products = [v for k,v,_,_ in real_crops(archive,plan,Path(td)) if k==1]
    x,y = produce("train",products)
    samples = x.reshape(-1,x.shape[-1])
    scaler = StandardScaler().fit(samples)
    model = LogisticRegression(C=.15,max_iter=500,random_state=18600)
    model.fit(scaler.transform(samples),np.repeat(y.ravel(),3))
    bank = dict(mean=scaler.mean_,scale=scaler.scale_,coef=model.coef_[0],intercept=model.intercept_[0])
    def evaluate(split):
        v,c = produce(split)
        s = v.reshape(-1,x.shape[-1])
        pred = probability(s,bank)
        if np.max(abs(pred-model.predict_proba(scaler.transform(s))[:,1]))>1e-5:
            raise ValueError("Export drift")
        a,b = np.median(pred.reshape(len(v),2,3),axis=2).T
        return (c[:,0]<c[:,1]).astype(int),transition(a,b)
    vy,vp = evaluate("validation")
    cy,cp = evaluate("calibration")
    cutoff = float(operating_point(cy,cp))
    np.savez_compressed(out/"weights.npz",cutoff=cutoff,**bank)
    report = dict(families=FAMILIES,training_pairs=len(x),training_patches=len(samples),
                  crops=len(products),archive=plan["real"]["archive_sha256"],seed=18600,
                  calibration=operating_metrics(cy,cp>=cutoff),validation=operating_metrics(vy,vp>=cutoff),
                  threshold=cutoff,sklearn=sklearn.__version__,cv=cv.__version__,np=np.__version__,
                  runtime_s=time.perf_counter()-start,model_sha256=digest(out/"weights.npz"),
                  trainer_sha256=digest(Path(__file__)),research_only=True)
    write(out/"fit.json",report)
    print(json.dumps(report))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
