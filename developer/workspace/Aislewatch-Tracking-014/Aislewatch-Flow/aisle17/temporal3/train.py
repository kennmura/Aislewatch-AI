"""Train on generated full interaction strips with independent calibration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time

import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from tools.pilot_train import real_crops, pattern, HERE
from edge.pilot_features import infer, export
from ..temporal import operating_metrics
from ..temporal_eval import digest
from ..temporal_train import operating_point
from . import S,H,W,appearance,signature

FAMILIES = {"train":list(range(17300,17310)), "val":[17310,17311,17312],
            "calibration":[17313,17314,17315]}


def clip(r,site,category,real):
    bg = r.uniform(45,185) + r.normal(0,10,(1,1,3))
    base = np.clip(bg + r.normal(0,9,(H,W,3)),0,255).astype(np.uint8)
    base = cv.GaussianBlur(base,(3,3),0)
    skin = r.uniform(80,225)
    arm = np.clip(skin*np.array([r.uniform(.38,.95),r.uniform(.62,.94),1]),0,245)
    if r.random() < .12:
        arm = r.uniform(15,210,3)
    package = (real[int(r.integers(len(real)))] if real and r.random() < .45
               else pattern(r,1,site))
    if r.random() < .4:
        package = package.copy()
        package[:5] = r.integers(175,255,3)
        package[len(package)//2:len(package)//2+3] = r.integers(10,90,3)
    if r.random() < .22:
        # A second item remains in the observation during both phases.
        q = cv.resize(pattern(r,1,site),(S,S))
    else:
        q = None
    phases = []
    for held in (category in (2,3),category in (0,2)):
        x = int(r.integers(S,W-S))
        series = []
        for j in range(4):
            y = int(r.integers(-5,S*2))
            x = int(np.clip(x+r.integers(-5,6),S,W-S))
            img = base.copy()
            cv.line(img,(x,y+6),(x+int(r.integers(-S,S)),H),
                    tuple(map(int,arm)),int(r.integers(11,19)))
            for a in range(4):
                cv.line(img,(x-6+4*a,y),(x-6+4*a,y+7),
                        tuple(map(int,arm*r.uniform(.8,1.1))),3)
            if held:
                w,h = map(int,r.integers(9,26,2))
                left,top = x-w//2,max(0,y-4)
                h = min(h,H-top)
                img[top:top+h,left:left+w] = cv.resize(package,(w,h))
                if r.random() < .6:
                    cv.circle(img,(left,top+h//2),4,tuple(map(int,arm)),-1)
            if q is not None:
                img[S:2*S,1:S+1] = q
            if r.random() < .3:
                img = cv.GaussianBlur(img,(5,5),1.3)
            shot = cv.convertScaleAbs(img,alpha=r.uniform(.88,1.1),beta=r.uniform(-6,6))
            series.append(appearance(shot,base))
        phases.append(series)
    return signature(*phases)


def data(which,real=()):
    if real and which != "train":
        raise ValueError("No train crops outside training")
    x,y = [],[]
    for family in FAMILIES[which]:
        r = np.random.default_rng(family)
        for n in range(100):
            x.append(clip(r,family,n%4,real))
            y.append(int(n%4 == 0))
    return np.asarray(x,np.float32),np.asarray(y)


def main(archive,out):
    start = time.perf_counter()
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    plan = json.loads((HERE/"pilot_plan.json").read_text())
    with TemporaryDirectory() as td:
        real = real_crops(archive,plan,Path(td))
    products = [im for k,im,_,_ in real if k==1]
    x,y = data("train",products)
    vx,vy = data("val")
    cx,cy = data("calibration")
    forest = ExtraTreesClassifier(n_estimators=96,max_depth=10,min_samples_leaf=3,
                                  class_weight="balanced",random_state=17301,n_jobs=1).fit(x,y)
    bank = {}
    export(forest,"trees",bank)
    v = infer(bank["trees"],vx)[:,1]
    if np.max(abs(v-forest.predict_proba(vx)[:,1])) > 1e-4:
        raise ValueError("Export drift")
    p = infer(bank["trees"],cx)[:,1]
    cutoff = operating_point(cy,p)
    bank["cutoff"] = np.array(cutoff)
    np.savez_compressed(out/"weights.npz",**bank)
    report = dict(families=FAMILIES, seed=17301, generated_rows=[len(x),len(vx),len(cx)],
                  real_training_chips=len(products),archive=plan["real"]["archive_sha256"],
                  validation=operating_metrics(vy,v>=.5),calibration=operating_metrics(cy,p>=cutoff),
                  cutoff=cutoff,model_sha256=digest(out/"weights.npz"),
                  runtime_s=time.perf_counter()-start, research_only=True)
    (out/"fit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
