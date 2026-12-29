"""H19, offline visibility veto. No biometrics, contact assertion or stored landmarks."""
from collections import defaultdict,Counter
from pathlib import Path
from threading import Event
import time,sys
import cv2 as cv
import numpy as np
from aisle18.replay import (RUNS,CASES,load,write,digest,memory,inputs,frames)
from . import combine,joint

STUDY = RUNS/"hand19"
PIN = dict(palm19="78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
           hand19="db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c")


def anchors():
    parts = []
    for side,count in ((24,2),(12,6)):
        y,x = np.indices((side,side))
        grid = (np.c_[x.ravel(),y.ravel()].astype("f")+.5)*(192/side)
        parts.append(np.repeat(grid,count,axis=0))
    return np.vstack(parts)


def blob(im):
    return cv.cvtColor(im,cv.COLOR_BGR2RGB)[None].astype("f")/255


def square(center,length,target):
    if length<=0 or not np.isfinite(length):
        raise ValueError("Invalid region")
    k = target/length
    return np.array([[k,0,target/2-center[0]*k],[0,k,target/2-center[1]*k]],float)


def transform(pts,affine):
    return np.asarray(pts)@affine[:,:2].T+affine[:,2]


def crop_matrix(palm):
    # Orient the wrist-to-middle-finger direction upwards. Map the original image
    # directly to model space to preserve subpixel alignment.
    x,y = palm[2]-palm[0]
    if np.hypot(x,y)<1:
        return None
    rot = cv.getRotationMatrix2D((0.,0.),float(np.degrees(np.arctan2(y,x))+90),1)
    local = transform(palm,rot)
    extents = np.ptp(local,axis=0)
    if min(extents)<1:
        return None
    center = local.min(axis=0)+extents*np.array([.5,.1])
    box = square(center,3*max(extents),224)
    return box@np.vstack([rot,[0.,0.,1.]])


def verify_models(folder):
    if {k:digest(folder/(k+".onnx")) for k in PIN}!=PIN:
        raise ValueError("Unrecognized hand estimator")


class Detector:
    def __init__(self,folder):
        verify_models(folder)
        self.palm,self.pose = [cv.dnn.readNetFromONNX(str(folder/(k+".onnx"))) for k in PIN]
        self.grid = anchors()

    def detect(self,image,matrix):
        rgb = blob(cv.warpAffine(image,matrix,(192,192)))
        self.palm.setInput(rgb)
        loc,cls = self.palm.forward(self.palm.getUnconnectedOutLayersNames())
        if loc.shape!=(1,2016,18) or cls.shape!=(1,2016,1):
            raise ValueError("Palm model contract")
        ids = np.flatnonzero(cls[0,:,0]>0)
        if not len(ids):
            return []
        size = loc[0,ids,2:4]
        boxes = np.c_[self.grid[ids]+loc[0,ids,:2]-.5*size,size]
        scores = 1/(1+np.exp(-cls[0,ids,0]))
        keep = cv.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.50,.30)
        inverse = cv.invertAffineTransform(matrix)
        hulls = []
        for index in np.ravel(keep)[:8]:
            i = ids[index]
            hand = transform(self.grid[i]+loc[0,i,4:].reshape(7,2),inverse)
            mat = crop_matrix(hand)
            if mat is None:
                continue
            self.pose.setInput(blob(cv.warpAffine(image,mat,(224,224))))
            locations,conf,_,_ = self.pose.forward(self.pose.getUnconnectedOutLayersNames())
            if locations.shape!=(1,63) or conf.shape!=(1,1):
                raise ValueError("Pose model contract")
            if not .80<=float(conf[0,0])<=1:
                continue
            xy = transform(locations.reshape(21,3)[:,:2],cv.invertAffineTransform(mat))
            if np.isfinite(xy).all():
                hulls.append(cv.convexHull(xy.astype("f")))
        return hulls


def relation(box,hulls):
    if not hulls:
        return "unknown"
    l,t,r,b = box
    poly = np.array([[l,t],[r,t],[r,b],[l,b]],"f")
    for h in hulls:
        if len(h)<3 or cv.contourArea(h)<=0:
            return "unknown"
        area,_ = cv.intersectConvexConvex(poly,h)
        if area<0:
            return "unknown"
        if area>0:
            return "overlap"
    return "other_position"


def decision(whole,local,disputed):
    if disputed:
        return "disputed"
    if "overlap" in (whole,local):
        return "overlap"
    if "other_position" in (whole,local):
        return "other_position"
    return "unknown"


def analyze(detector,file,end,tracks,stop):
    schedule = defaultdict(list)
    for tr in tracks:
        for t,x,y,u,v,_ in tr["points"]:
            if x is not None and round(t*10)%2==0:
                schedule[round(t*10)].append((tr["item_id"],[x,y,u,v],t in tr["disputes"]))
    n = calls = 0
    result = []
    start = time.perf_counter()
    for t,im,_ in frames(file,stop,10,1800):
        if t<.5:
            continue
        if t>=end:
            break
        if stop.is_set():
            raise InterruptedError()
        if abs(.5+n/10-t)>1e-6:
            raise ValueError("Clock discontinuity")
        n+=1
        items = schedule.pop(round(10*t),())
        if not items:
            continue
        h,w = im.shape[:2]
        hands = detector.detect(im,square([w/2,h/2],max(h,w),192))
        calls+=1
        for key,box,dispute in items:
            rect = np.asarray(box)*[w,h,w,h]
            extent = rect[2:]-rect[:2]
            focal = square(rect[:2]+extent/2,6*max(extent),192)
            nearby = detector.detect(im,focal)
            wide,near = relation(rect,hands),relation(rect,nearby)
            result.append([key,round(t*10),wide,near,decision(wide,near,dispute)])
    if schedule or n!=(end-.5)*10:
        raise ValueError("Incomplete history")
    stats = [dict(Counter(row[i] for row in result)) for i in (2,3,4)]
    return dict(source_sha256=digest(file),evidence=result,counts=stats,full_calls=calls,
                local_calls=len(result),elapsed_s=time.perf_counter()-start,peak_bytes=memory(),
                status="NO-GO",staff=None,contact=None,placement=None,research_only=True)


def stamp(raw):
    return dict(manifest=digest(raw/"predictions.json"),weights=PIN,joint=joint.stamp(),
                combine=digest(Path(combine.__file__)),module=digest(Path(__file__)),
                plan=digest(STUDY/"PLAN.md"),opencv=cv.__version__,numpy=np.__version__)


def run(media,models,raw,out):
    cv.setNumThreads(1)
    receipt = stamp(raw)
    detector = Detector(models)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for k,(end,_) in CASES.items():
        path,_ = inputs(media,k)
        rows, = [tr for name,tr,_ in combine.routes(raw,k) if name=="joint"]
        data = analyze(detector,path,end,rows,Event())
        write(out/(k+".json"),data)
        print(k,data["counts"],data["elapsed_s"],data["peak_bytes"],flush=True)
    verify_models(models)
    if stamp(raw)!=receipt:
        raise ValueError("Configuration changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
