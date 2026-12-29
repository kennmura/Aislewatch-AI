"""Procedural camera variation. Original generator remains unchanged."""
import numpy as np
import cv2 as cv
from .scene import scene

def varied(seed):
    if not (20000<=seed<20400 or 30000<=seed<30120): raise ValueError('unregistered seed')
    rng=np.random.default_rng(40000+seed)
    images,labels=scene(seed)
    mid=np.array([160.,100.])
    amplitude=rng.uniform(-65,65,size=2)
    phase=rng.uniform(-2,2)
    scale=float(rng.uniform(-.20,.26))
    tilt=float(rng.uniform(-.32,.32))
    roll=float(rng.uniform(-14,14))
    change=float(rng.uniform(.3,2.7))
    out=[]; truth=[]
    for t in range(41):
        f=t/40
        mix=np.sin(np.pi*f)**2
        j=round(40*f**change)
        delta=amplitude*mix+rng.normal(0,1.4,2)
        mat=cv.getRotationMatrix2D(tuple(mid),roll*mix,1+scale*mix)
        mat[:,2]+=delta
        im=cv.warpAffine(images[j],mat,(320,200),borderMode=cv.BORDER_REPLICATE)
        im=cv.convertScaleAbs(im,alpha=1+tilt*mix,beta=8*np.sin(phase+f*12))
        out.append(cv.GaussianBlur(im,(3,3),.7))
        if labels[j] is None:
            truth.append(None); continue
        x,y,u,v=labels[j]
        coords=np.array([[x,y,1],[u,y,1],[x,v,1],[u,v,1]])@mat.T
        lo=np.maximum([0,0],coords.min(0)); hi=np.minimum([320,200],coords.max(0))
        truth.append([*lo.tolist(),*hi.tolist()] if np.all(hi>lo) else None)
    return out,truth
