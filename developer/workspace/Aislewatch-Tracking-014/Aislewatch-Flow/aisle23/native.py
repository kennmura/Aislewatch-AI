"""N23. Two for two on observed frames. Does not emit placements or alerts."""
from math import isfinite
import numpy as np
import cv2 as cv
from aisle22 import exclusive as e

WIDTH=32
HALF=WIDTH//2
SEP=.04
SIM=.85
DRIFT=2.


def move(previous,image,at):
    """Unique peak in this frame only. A failed search is never propagated."""
    h,w=image.shape[:2]
    x,y=at
    anchor=previous[y-HALF:y+HALF,x-HALF:x+HALF]
    if anchor.shape!=(WIDTH,WIDTH,3) or max(cv.meanStdDev(anchor)[1].ravel())<1:
        return None
    u,v=max(0,x-HALF-WIDTH),max(0,y-HALF-WIDTH)
    sub=image[v:y+WIDTH+HALF,u:x+WIDTH+HALF]
    scores=cv.matchTemplate(sub,anchor,cv.TM_CCOEFF_NORMED)
    if not np.isfinite(scores).all():
        return None
    yy,xx=np.ogrid[:scores.shape[0],:scores.shape[1]]
    scores[(xx+u+HALF-x)**2+(yy+v+HALF-y)**2>WIDTH**2]=-2.
    _,peak,_,(a,b)=cv.minMaxLoc(scores)
    if peak<SIM:
        return None
    scores[(xx-a)**2+(yy-b)**2<(WIDTH//4)**2]=-2.
    if peak-cv.minMaxLoc(scores)[1]<SEP:
        return None
    return a+u+HALF,b+v+HALF


def path(stack,start):
    travel=[start]
    for image,after in zip(stack,stack[1:]):
        step=[move(image,after,p) for p in travel[-1]]
        if any(p is None for p in step):
            return None
        if max(abs(a-b) for a,b in zip(*step))<WIDTH:
            return None
        travel.append(step)
    return np.asarray(travel)


def link(frames,times,boxes):
    """Return +1 for order, -1 for opposite order, 0 for no supported order."""
    if len(frames)!=4 or len(times)!=4 or any(type(t) not in (float,int) or
            not isfinite(t) or abs((t-times[0])-i/30)>1e-7 for i,t in enumerate(times)):
        return 0,"clock"
    if any(not isinstance(im,np.ndarray) or im.dtype!=np.uint8 or im.ndim!=3
           or im.shape[2]!=3 or im.shape!=frames[0].shape for im in frames):
        return 0,"image"
    shape=frames[0].shape[:2][::-1]
    if not e.c.allowed(boxes):
        return 0,"box"
    anchor=[]
    for row in boxes[1:]:
        pair=[]
        for box in row:
            l,t,r,b=e.rect(box,shape)
            if r-l!=WIDTH or b-t!=WIDTH:
                return 0,"scale"
            pair.append((l+HALF,t+HALF))
        if max(abs(a-b) for a,b in zip(*pair))<WIDTH:
            return 0,"shared_pixels"
        anchor.append(pair)
    forward=path(frames,anchor[0])
    backward=path(frames[::-1],anchor[1])
    if forward is None or backward is None:
        return 0,"unobserved"
    valid=[]
    for order in (1,-1):
        if np.max(np.linalg.norm(forward-backward[::-1,::order,:],axis=2))<=DRIFT:
            valid.append(order)
    return (valid[0],"agreed") if len(valid)==1 else (0,"conflict")


def decide(frames,times,boxes,visual):
    if type(visual) is not int or visual not in (-1,0,1):
        raise ValueError("Invalid appearance evidence")
    if not visual:
        return 0,"appearance"
    v,reason=link(frames,times,boxes)
    if not v:
        return 0,reason
    return (v,"agreed") if v==visual else (0,"disagree")
