"""Motion away from an endpoint box, only using video and geometry."""
import math
import numpy as np
import cv2 as cv

from ..motion import COUNT, geometry


def radius(points, box):
    l,t,r,b=box
    xx,yy=points.T
    dx=np.maximum(0,np.maximum(l-xx,xx-r+1))
    dy=np.maximum(0,np.maximum(t-yy,yy-b+1))
    return np.hypot(dx,dy)/min(r-l,b-t)


def bridge(im,box,bright=False):
    """Conservative obstacle cue. Also sees shelf struts, rims and shadows."""
    x,y,u,v=box
    side=min(u-x,v-y)
    high=im.max(2)
    # Dark, roughly achromatic connected surfaces. No skin or face logic.
    band=high>208 if bright else high<128
    area=(band&(high-im.min(2)<40)).astype('uint8')
    diameter=2*max(1,int(.025*side))+1
    area=cv.morphologyEx(area,cv.MORPH_OPEN,np.ones((diameter,diameter),np.uint8))
    n,labels,stats,_=cv.connectedComponentsWithStats(area)
    for lab in np.unique(labels[y:v,x:u]):
        if lab and stats[lab,4] >= .05*side**2:
            rows,cols=np.nonzero(labels==lab)
            if radius(np.c_[cols,rows],box).max() > .35:
                return True
    return False


def paths(frames,box):
    blank=dict(visible=False,outgoing=0,conflict=0,count=0,bridge=None,bright=None)
    if len(frames)!=COUNT or not geometry(box,*frames[-1].shape[1::-1]):
        return blank
    h,w=frames[-1].shape[:2]
    x,y,u,v=box
    side=min(u-x,v-y)
    pad=math.ceil(1.5*side)
    left,top=max(0,x-pad),max(0,y-pad)
    lbox=(x-left,y-top,u-left,v-top)
    rgb=[f[top:min(h,v+pad),left:min(w,u+pad)] for f in frames]
    gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in rgb]
    barrier=bridge(rgb[-1],lbox)
    pts=cv.goodFeaturesToTrack(gray[-1],300,.01,max(4,side*.05),blockSize=5)
    if pts is None:
        return blank
    pts=pts.reshape(-1,2)
    tracks=np.full((len(pts),COUNT),np.nan)
    tracks[:,0]=radius(pts,lbox)
    ids=np.arange(len(pts))
    velocity=None
    opts=dict(criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,20,.02))
    for k in range(1,COUNT):
        recent=gray[-k]
        prev=gray[-k-1]
        # First estimate motion using a pyramid. Small, predicted patches
        # thereafter reduce contamination by the newly revealed background.
        first=velocity is None
        params=dict(winSize=(15,15),maxLevel=2) if first else dict(
            winSize=(5,5),maxLevel=0,flags=cv.OPTFLOW_USE_INITIAL_FLOW)
        prior=None if first else pts+velocity
        back,ok,err=cv.calcOpticalFlowPyrLK(recent,prev,pts,prior,**params,**opts)
        prior=None if first else back-velocity
        second,s2,e2=cv.calcOpticalFlowPyrLK(prev,recent,back,prior,**params,**opts)
        err_fb=np.linalg.norm(pts-second,axis=1)
        valid=(ok.ravel()>0)&(s2.ravel()>0)&(err_fb<1.)&(err.ravel()<=20)&(e2.ravel()<=20)
        valid &= (back[:,0]>=0)&(back[:,0]<prev.shape[1])&(back[:,1]>=0)&(back[:,1]<prev.shape[0])
        if not valid.any():
            break
        ids=ids[valid]
        velocity=back[valid]-pts[valid]
        pts=back[valid]
        tracks[ids,k]=radius(pts,lbox)
    mature=np.isfinite(tracks[:,3])
    near=np.nanmin(tracks,1)
    far=np.nanmax(tracks,1)
    now=tracks[:,0]
    outgoing=mature&(near<=.04)&(now-near>=.25)&(tracks[:,:2].min(1)>=.1)
    conflict=mature&(tracks[:,:2].min(1)<=.04)&(far-now>=.25)
    return dict(visible=bool(outgoing.sum()>=3 and not conflict.any()),
                count=int(mature.sum()),outgoing=int(outgoing.sum()),
                conflict=int(conflict.sum()),bridge=barrier,bright=bridge(rgb[-1],lbox,True))


def joined(seq,boxes,old):
    views=[paths(seq,b) for b in boxes]
    rest=old["rest"]
    visible=all(v["visible"] for v in views)
    guarded=rest and visible and all(v["bridge"] is False for v in views)
    return dict(views=views,path=visible,signal=rest and visible,guarded=guarded,
                dual_guard=guarded and all(v["bright"] is False for v in views))
