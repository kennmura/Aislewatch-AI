"""P20 proposals remain necessary. Unknown stereo evidence withholds dependent decisions."""
from dataclasses import dataclass
from math import isfinite
from copy import deepcopy
import cv2 as cv
import numpy as np
from aisle20.placement import inspect as original
from aisle19.repeat import reconcile

W,H=960,540
FOCAL=820.
BASE=.20
MAX_D=130
R=5
OFFSETS=((-12,-6),(0,8),(12,-6))
K=np.array(((FOCAL,0,W/2),(0,FOCAL,H/2),(0,0,1.)),np.float64)
A=K@np.c_[np.eye(3),np.zeros(3)]
B=K@np.c_[np.eye(3),[-BASE,0.,0.]]


@dataclass(frozen=True)
class Pair:
    stamp_a:int
    stamp_b:int
    a:np.ndarray
    b:np.ndarray
    volume:dict
    geometry:str="fixture-rectified-27"
    role:tuple=("left","right")


def ncc(strip,patch):
    if patch.std()<12:
        return None
    score=cv.matchTemplate(strip,patch,cv.TM_CCOEFF_NORMED)[0]
    if not np.isfinite(score).all() or score.max()<.90:
        return None
    winner=int(score.argmax())
    if np.any(score[np.abs(np.arange(len(score))-winner)>2]>=.80):
        return None
    return winner


def estimate(pair,box,reference):
    """Compute disparity from two pixel strips and triangulate. Never use supplied depth labels."""
    x0,y0,x1,y1=box
    x,y=round(W*(x0+x1)/2),round(H*(y0+y1)/2)
    if x-18<W*x0 or x+18>W*x1 or y-14<H*y0 or y+14>H*y1:
        return None
    if min(x,y)<20 or x+20>=W or y+20>=H:
        return None
    left=[]
    right=[]
    disparity=[]
    current=[]
    for i,(dx,dy) in enumerate(OFFSETS):
        u,v=x+dx,y+dy
        rows=slice(v-R,v+R+1)
        pat=pair.a[rows,u-R:u+R+1]
        if reference is not None and ncc(pat,reference[i])!=0:
            return None
        lo=max(R,u-MAX_D)
        shift=ncc(pair.b[rows,lo-R:u+R+1],pat)
        if shift is None:
            return None
        other=lo+shift
        if not 16<=u-other<MAX_D:
            return None
        back=ncc(pair.a[rows,other-R:min(W,other+MAX_D+R+1)],pair.b[rows,other-R:other+R+1])
        if back!=u-other:
            return None
        current.append(pat.copy())
        left.append((u,v))
        right.append((other,v))
        disparity.append(u-other)
    if max(disparity)-min(disparity)>1:
        return None
    q=cv.triangulatePoints(A,B,np.array(left,float).T.copy(),np.array(right,float).T.copy())
    if not np.isfinite(q).all() or np.any(np.abs(q[3])<1e-9):
        return None
    depths=q[2]/q[3]
    if (depths<=0).any() or not np.allclose(depths,FOCAL*BASE/np.array(disparity),rtol=1e-6):
        return None
    # Rectified model only. Assume +/-1.25 px disparity and +/-0.5% in f*baseline,
    # plus 4 cm on either side of the observed surface. Unverified outside this study.
    dz=.040
    near=.995*FOCAL*BASE/(max(disparity)+1.25)-dz
    far=1.005*FOCAL*BASE/(min(disparity)-1.25)+dz
    return near,far,float(np.median(depths)),current


def observe(pair,frame,tick,anchor):
    if (type(pair) is not Pair or pair.geometry!="fixture-rectified-27" or pair.role!=("left","right") or
        type(pair.stamp_a) is not int or type(pair.stamp_b) is not int or
        pair.stamp_a!=tick*100 or pair.stamp_b!=pair.stamp_a or
        frame.t!=tick/10 or frame.cut is not False or len(frame.products)!=1 or
        any(type(im) is not np.ndarray or im.dtype!=np.uint8 or im.shape!=(H,W) for im in (pair.a,pair.b))):
        return None
    value=estimate(pair,frame.products[0].box,anchor)
    if value is None:
        return None
    near,far,center,texture=value
    good={}
    if type(pair.volume) is not dict:
        return None
    for key,interval in pair.volume.items():
        if (type(key) is not str or type(interval) is not tuple or len(interval)!=2 or
                any(type(n) not in (int,float) or not isfinite(n) for n in interval)):
            return None
        a,b=interval
        if not 0<a<b<=10:
            return None
        if a<=near and far<=b:
            good[key]=center-(a+b)/2
    return good,texture


def screen(case,pairs):
    """One continuously visible item. Never trust an incoming proposal or fabricated parent."""
    raw,zones,frames=case.inputs()
    key=raw["source_sha256"]
    base=original(raw,zones,frames,source_sha256=key)
    joined=reconcile(raw,zones,frames,source_sha256=key)
    status=deepcopy(base)
    status.update(version="D27-generated",recovered=[],removals=[])
    support=[]
    fixed=None
    for i,(frame,pair) in enumerate(zip(frames,pairs,strict=True)):
        try:
            result=observe(pair,frame,i,fixed)
        except (ValueError,TypeError,ArithmeticError,IndexError,cv.error):
            result=None
        if result is not None:
            if fixed is None:
                fixed=result[1]
            support.append(result[0])
        else:
            support.append(None)
    gap=next((i for i,a in enumerate(support) if a is None),len(support))
    for name in sorted(base["flows"],key=lambda n:n in joined["fresh"]):
        prior=base["flows"][name]
        record=status["flows"][name]
        record["events"]=[]
        if name in base["recovered"]:
            parent=joined["fresh"][name]["parent"]
            previous=status["flows"][parent]
            if previous["state"]!="shelf":
                record.update(state="open",reason="previous_withheld")
                continue
            row=next(v for v in raw["tracks"] if v["item_id"]==name)
            if gap<=round(row["seed_time"]*10):
                previous.update(state="open",reason="uncertain_regrasp")
                record.update(state="open",reason="interrupted_depth")
                continue
            status["recovered"].append(name)
        for event in prior["events"]:
            start=round(event["seconds"]*10)-1
            end=round(event["confirmed_at"]*10)
            if not 0<=start<=end<gap:
                record.update(state="open",reason="interrupted_depth")
                break
            if event["kind"]!="reopen":
                target=event["destination"]
                samples=support[start:end+1]
                if any(target not in d for d in samples):
                    record.update(state="open",reason="depth_unresolved")
                    break
                zs=[d[target] for d in samples]
                if max(zs)-min(zs)>.045:
                    record.update(state="open",reason="depth_motion")
                    break
            else:
                status["removals"].append(name)
            record["events"].append(deepcopy(event))
        else:
            if gap<len(support) and record["state"]!="open":
                record.update(state="open",reason="later_gap")
    return status
