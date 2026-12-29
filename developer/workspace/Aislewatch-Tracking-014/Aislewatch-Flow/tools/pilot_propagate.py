"""Offline proposals only. Hard allowlist of three training recordings. No test inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

TRAIN={
    752:"58ded872a2cbaf8980f394fdd97a629e5ba15674e1487f8b3edb7374d927ef44",
    1243:"9e2c72668b01f94915101e8a74b30bdd76b4f158c4a19c1e6d1c3225fd5e4c92",
    2067:"d9c576e0b125b7bc7f9fe7907ea1184fe744272a1dfd8d87f942774b1a9e169a",
}
ANNOTATIONS="7f02c0aeba04ddf68933108d1973684b1c5bfdfd27b2b419e6e484f2bfd18021"
SIZE=340
HERE=Path(__file__).resolve().parent

def source(root,scene,split):
    if split!="train" or scene not in TRAIN:
        raise ValueError("Only the approved train episodes are accepted")
    path=Path(root)/f"scene-{scene:06d}.mp4"
    if (path.is_symlink() or path.stat().st_size>1_000_000 or
            hashlib.sha256(path.read_bytes()).hexdigest()!=TRAIN[scene]):
        raise ValueError("Training video digest mismatch")
    return path

def read(path):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
    frames=[]
    try:
        while cap.isOpened() and len(frames)<33:
            ok,frame=cap.read()
            if not ok:break
            frames.append(cv2.resize(frame,(SIZE,SIZE),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    if len(frames)!=32:raise ValueError("Training video decode failed")
    return frames

def labels(scene):
    f=HERE/"pilot_boxes.csv"
    if hashlib.sha256(f.read_bytes()).hexdigest()!=ANNOTATIONS:
        raise ValueError("Unexpected label revision")
    truth={}
    with f.open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if int(row["scene"])!=scene or row["label"]!="product":continue
            t,cx,cy,x,y,w,h=[int(row[k]) for k in "frame cx cy x y w h".split()]
            truth[t]=(2*cx-70+x,2*cy-70+y,w,h)
    return truth

def mask_for(im,box):
    x,y,w,h=map(int,box)
    H,W=im.shape[:2]
    if x<=0 or y<=0 or x+w>=W or y+h>=H or min(w,h)<6:return None
    # Keep graph cuts local. No labels are supplied on the neighboring frame.
    left,top=max(x-10,0),max(y-10,0)
    roi=im[top:y+h+10,left:x+w+10].copy()
    mask=np.zeros(roi.shape[:2],np.uint8)
    try:
        cv2.grabCut(roi,mask,(x-left,y-top,w,h),None,None,2,cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg=np.zeros((H,W),np.uint8)
    fg[top:top+len(mask),left:left+mask.shape[1]]=(mask&1)*255
    if cv2.countNonZero(fg)<.10*w*h:return None
    return fg

def step(before,after,box,mask,reference):
    a,b=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (before,after)]
    points=cv2.goodFeaturesToTrack(a,50,.01,2,mask=mask,blockSize=3)
    if points is None or len(points)<3:return None,"weak_foreground"
    points=points.reshape(-1,2)
    x,y,w,h=box
    r=max(28,w,h)
    u,v=max(0,x-r),max(0,y-r)
    region=b[v:y+h+r,u:x+w+r]
    patch=a[y:y+h,x:x+w]
    if np.std(patch)<5:return None,"low_texture"
    scores=cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
    _,best,_,(X,Y)=cv2.minMaxLoc(scores)
    scores[max(0,Y-h//2):Y+h//2+1,max(0,X-w//2):X+w//2+1]=-1
    if best<.40:return None,"appearance_loss"
    if best-float(scores.max())<.055:return None,"competing_matches"
    initial=np.array([u+X-x,v+Y-y],np.float32)
    kw=dict(winSize=(13,13),maxLevel=1,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    future,ok,_=cv2.calcOpticalFlowPyrLK(a,b,points,points+initial,**kw)
    back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,future,points.copy(),**kw)
    good=(ok.ravel()==1)&(valid.ravel()==1)&(np.linalg.norm(back-points,axis=1)<1.8)
    d=future-points
    good &= np.linalg.norm(d-initial,axis=1)<max(4,.30*min(w,h))
    if good.sum()<max(3,.35*len(points)):return None,"flow_disagreement"
    dx,dy=map(int,np.rint(np.median(d[good],axis=0)))
    nxt=x+dx,y+dy,w,h
    fg=mask_for(after,nxt)
    if fg is None:return None,"mask_lost"
    nx,ny=nxt[:2]
    current=b[ny:ny+h,nx:nx+w]
    if cv2.matchTemplate(current,reference,cv2.TM_CCOEFF_NORMED)[0,0]<.30:
        return None,"seed_drift"
    return (nxt,fg),"proposal"

def propose(frames,seed,box,start,end):
    """Propagate from one seed. No other annotations enter tracking."""
    cv2.setRNGSeed(151228)
    starts=mask_for(frames[seed],box)
    x,y,w,h=box
    ref=cv2.cvtColor(frames[seed][y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    out={}
    for sign,limit in ((-1,start),(1,end)):
        state=(box,starts) if starts is not None else None
        cause="seed_mask_lost" if not state else "after_break"
        for i in range(seed+sign,limit+sign,sign):
            if state is not None:
                state,cause=step(frames[i-sign],frames[i],state[0],state[1],ref)
            out[i]=(state,cause)
            if not state:cause="after_break"
    return out

def overlap(a,b):
    if not a:return 0.
    x,y,w,h=a;u,v,p,q=b
    area=max(0,min(x+w,u+p)-max(x,u))*max(0,min(y+h,v+q)-max(y,v))
    return area/(w*h+p*q-area)

def inspect(frames,scene,seed,outputs,review):
    # Operator sees only the proposal, never the comparison box.
    for i,(state,cause) in sorted(outputs.items()):
        if not state:continue
        box,mask=state
        im=frames[i].copy()
        x,y,w,h=box
        im[mask>0]=(im[mask>0].astype(float)*.6+np.array([12,92,15])).astype(np.uint8)
        cv2.rectangle(im,(x,y),(x+w,y+h),(0,255,255),1)
        cv2.putText(im,f"{scene} frame {i} seed {seed}",(4,18),0,.47,(255,255,255),1)
        cv2.imshow("a accept | r reject | u uncertain | q quit",im)
        choice=""
        while choice not in ("a","r","u","q"):choice=chr(cv2.waitKey(0)&255)
        if choice=="q":raise KeyboardInterrupt
        review.write(json.dumps(dict(scene=scene,frame=i,box=box,decision={"a":"accepted","r":"rejected","u":"uncertain"}[choice]))+"\n")
        review.flush()

def run(root,review=None):
    cv2.setNumThreads(1)
    report=dict(scope="training diagnostic only",method="GrabCut plus forward/backward Lucas-Kanade",
                version=1,labels_sha256=ANNOTATIONS,accepted_automatically=0,used_for_training=0,
                manual_review_time_s=None,release_score=None,episodes=[])
    for scene in TRAIN:
        frames=read(source(root,scene,"train"))
        truth=labels(scene)
        seed=sorted(truth)[len(truth)//2]
        started=perf_counter()
        outputs=propose(frames,seed,truth[seed],min(truth),max(truth))
        elapsed=perf_counter()-started
        details=[]
        for i,(state,cause) in sorted(outputs.items()):
            box=state[0] if state else None
            details.append(dict(frame=i,direction="backward" if i<seed else "forward",
                                box_xywh_340=box,status=cause,review_required=bool(box),
                                mask_pixels=cv2.countNonZero(state[1]) if state else 0,
                                iou=overlap(box,truth[i]) if i in truth else None))
        report["episodes"].append(dict(scene=scene,sha256=TRAIN[scene],seed=seed,seed_box=truth[seed],
                                        algorithm_seconds=elapsed,observations=details))
        if review is not None:inspect(frames,scene,seed,outputs,review)
    rows=[r for e in report["episodes"] for r in e["observations"]]
    checks=[r for r in rows if r["iou"] is not None]
    report["counts"]=dict(seeds=len(TRAIN),nonseed_frames=len(rows),generated=sum(r["review_required"] for r in rows),
        manual_nonseed_boxes=len(checks),proposed_at_manual_frame=sum(r["review_required"] for r in checks),
        matched_at_iou_030=sum(r["iou"]>=.30 for r in checks),mean_iou_including_misses=sum(r["iou"] for r in checks)/len(checks))
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--review",type=Path,help="New private review JSONL. Opens local review windows.")
    a=parser.parse_args()
    if a.output.exists():raise SystemExit("Choose an unused output filename")
    if a.review:
        try:
            with a.review.open("x",encoding="utf8") as f:report=run(a.training_directory,f)
        finally:cv2.destroyAllWindows()
    else:report=run(a.training_directory)
    with a.output.open("x",encoding="utf8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(report["counts"])
