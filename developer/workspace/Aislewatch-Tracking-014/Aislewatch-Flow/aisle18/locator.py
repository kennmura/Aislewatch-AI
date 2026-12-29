"""L18. Train on the old research training whitelist with synthetic contexts."""
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2 as cv
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from aisle17.temporal import operating_metrics
from aisle17.temporal_train import operating_point
from tools.pilot_train import HERE, real_crops, pattern
from edge.pilot_features import export,infer
from .replay import STUDY, digest, load, memory, write

FAMILIES = dict(train=list(range(18001,18013)),validation=[18013,18014,18015],
                calibration=[18016,18017,18018])
SIDE = 80
S = 18


def propose(im,bg):
    change = cv.GaussianBlur(cv.absdiff(im,bg),(3,3),0).max(2)
    fg = np.float32(change>26)
    g = cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    edge = np.float32(cv.Canny(g,45,100)>0)
    b,green,r = cv.split(im.astype("f"))
    sat = cv.cvtColor(im,cv.COLOR_BGR2HSV)[:,:,1].astype("f")/255
    y = g.astype("f")/255
    d = np.abs(cv.Laplacian(y,cv.CV_32F))
    desc = np.stack([fg,fg*edge,fg*d,fg*y,fg*y*y,fg*sat,fg*sat**2,
                     fg*(y>.72),fg*(y<.18),fg*(sat>.56),fg*(b>r+10),
                     fg*(green>r+10),fg*(r>green+65),fg*(change/255),
                     fg*(np.abs(r-b)<20),edge],axis=2).astype("f")
    all_x,boxes = [],[]
    for side in (14,20,28):
        yy,xx = np.mgrid[side//2:SIDE-side//2+1:4,side//2:SIDE-side//2+1:4]
        def pool(n):
            a = cv.boxFilter(desc,-1,(n,n),borderType=cv.BORDER_CONSTANT)[yy,xx]
            a[:,:,4] = np.sqrt(np.maximum(0,a[:,:,4]*a[:,:,0]-a[:,:,3]**2))
            a[:,:,6] = np.sqrt(np.maximum(0,a[:,:,6]*a[:,:,0]-a[:,:,5]**2))
            return a
        main = pool(side)
        use = main[:,:,0]>.26
        core,wide = pool(side//2),pool(side+8)
        all_x.append(np.concatenate([main,core,wide-main],axis=2)[use])
        boxes.append(np.stack([xx,yy,np.full_like(xx,side)],axis=2)[use])
    return np.concatenate(all_x),np.concatenate(boxes)


def frame(r,site,held,real):
    color = lambda:tuple(map(int,r.integers(10,240,3)))
    bg = np.clip(r.uniform(35,190)+r.normal(0,8,(SIDE,SIDE,3)),0,255).astype("uint8")
    for y in range(0,SIDE,int(r.integers(3,11))):
        cv.line(bg,(0,y),(SIDE,y),tuple(map(int,bg[y,0])),1)
    if r.random()<.85:
        bg[:15] = cv.resize(pattern(r,1,site),(SIDE,15))
        cv.line(bg,(0,14),(SIDE,14),color(),3)
    im = bg.copy()
    x,y = map(int,r.integers([20,15],[60,58]))
    skin = r.uniform(85,225)
    arm = tuple(map(int,skin*np.array([r.uniform(.38,.85),r.uniform(.62,.91),1.])))
    dx = int(r.integers(-32,33))
    cv.line(im,(x,y+5),(x+dx,SIDE),arm,int(r.integers(10,18)))
    cv.ellipse(im,(x,y),(8,11),0,0,360,arm,-1)
    for i in range(4):
        cv.line(im,(x-6+4*i,y-9),(x-5+4*i,y+3),tuple(int(a*.88) for a in arm),1)
    truth = None
    if held:
        patch = real[r.integers(len(real))] if real and r.random()<.48 else pattern(r,1,site)
        w,h = map(int,r.integers(11,30,2))
        patch = cv.resize(patch,(w,h))
        m = cv.getRotationMatrix2D((w/2,h/2),float(r.integers(-80,81)),1.)
        m[:,2] += [x-w/2,y-h/2]
        mask = cv.warpAffine(np.full((h,w),255,np.uint8),m,(SIDE,SIDE))>128
        im[mask] = cv.warpAffine(patch,m,(SIDE,SIDE))[mask]
        truth = cv.boundingRect(mask.astype("uint8"))
        if r.random()<.7:
            cv.circle(im,(x+w//2-1,y+3),5,arm,-1)
    if r.random()<.35:
        cv.line(im,(SIDE-2,SIDE),(SIDE-15,25),arm,10)
    if r.random()<.45:
        im = cv.GaussianBlur(im,(5,5),1.25)
    return cv.convertScaleAbs(im,alpha=r.uniform(.9,1.1),beta=r.uniform(-8,8)),bg,truth


def samples(split,real=()):
    if real and split!="train":
        raise ValueError("Training crops cannot enter another split")
    features,labels = [],[]
    for site in FAMILIES[split]:
        r = np.random.default_rng(site)
        for n in range(100):
            im,bg,b = frame(r,site,n%4!=0,real)
            x,boxes = propose(im,bg)
            u,v,s = boxes.T
            q = np.zeros(len(x))
            if b is not None:
                l,t,w,h = b
                area = np.maximum(0,np.minimum(u+s/2,l+w)-np.maximum(u-s/2,l))
                area *= np.maximum(0,np.minimum(v+s/2,t+h)-np.maximum(v-s/2,t))
                q = area/(w*h+s*s-area)
            for positive,valid in [(1,q>=.5),(0,q<=.20)]:
                ids = np.flatnonzero(valid)
                if len(ids):
                    ids = r.choice(ids,min(len(ids),10),replace=False)
                    features.extend(x[ids])
                    labels.extend([positive]*len(ids))
    return np.asarray(features,np.float32),np.asarray(labels)


def train(archive,out):
    start = time.perf_counter()
    cv.setNumThreads(1)
    ids = sum(FAMILIES.values(),[])
    if len(ids)!=len(set(ids)):
        raise ValueError("Family overlap")
    out.mkdir(parents=True,exist_ok=False)
    plan = load(HERE/"pilot_plan.json")
    with TemporaryDirectory() as tmp:
        crops = real_crops(archive,plan,Path(tmp))
    real = [patch for k,patch,_,_ in crops if k==1]
    if len(real)!=23:
        raise ValueError("Unexpected training data")
    x,y = samples("train",real)
    vx,vy = samples("validation")
    cx,cy = samples("calibration")
    clf = ExtraTreesClassifier(n_estimators=48,max_depth=11,min_samples_leaf=6,
                random_state=18181,class_weight="balanced",n_jobs=1).fit(x,y)
    bank = {}
    export(clf,"patch",bank)
    pred = infer(bank["patch"],vx)[:,1]
    if np.max(np.abs(pred-clf.predict_proba(vx)[:,1]))>1e-4:
        raise ValueError("Incompatible tree export")
    cal = infer(bank["patch"],cx)[:,1]
    cutoff = operating_point(cy,cal)
    bank["cutoff"] = np.array(cutoff)
    np.savez_compressed(out/"weights.npz",**bank)
    result = dict(research_only=True,scope="generated individual patches, no event truth",
        archive=plan["real"]["archive_sha256"],train_crops=len(real),seed=18181,
        train_recordings=sorted({s for k,_,s,_ in crops if k==1}),
        families=FAMILIES,images=[1200,300,300],patches=[len(y),len(vy),len(cy)],
        validation=operating_metrics(vy,pred>=.5),calibration=operating_metrics(cy,cal>=cutoff),
        cutoff=cutoff,weights=digest(out/"weights.npz"),plan=digest(STUDY/"LOCATOR-PLAN.md"),
        files={p.name:digest(p) for p in [Path(__file__),HERE/"pilot_plan.json",HERE/"pilot_boxes.csv",
                    HERE/"pilot_train.py",HERE.parent/"edge"/"pilot_features.py"]},
        versions=[np.__version__,cv.__version__,sklearn.__version__],
        elapsed_s=time.perf_counter()-start,peak_bytes=memory())
    write(out/"fit.json",result)
    print(result)


if __name__=="__main__":
    train(*map(Path,sys.argv[1:]))
