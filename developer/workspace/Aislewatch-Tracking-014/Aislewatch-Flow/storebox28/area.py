"""One-way, offline area advisory. A changing image is not sufficient evidence of liveness."""
from math import isfinite
import cv2 as cv
import numpy as np

def require(test):
    if not test: raise ValueError('area observations incomplete')

def rectangles(zones,width,height):
    require(type(zones) is dict and 0<len(zones)<=32)
    rect={}
    for name,box in zones.items():
        require(type(name) is str and name.strip() and len(name)<=64)
        require(type(box) in (list,tuple) and len(box)==4 and all(type(t) in (int,float) and isfinite(t) and 0<=t<=1 for t in box))
        x,y,u,v=[round(t*size) for t,size in zip(box,(width,height,width,height))]
        require(u-x>=48 and v-y>=32)
        rect[name]=np.s_[y:v,x:u]
    return rect

def assess(samples,zones,fps,seconds):
    require(type(fps) is int and 10<=fps<=60 and type(seconds) is int and 1<=seconds<=60)
    n=0; shape=None
    prev={};stats={}
    for t,im in samples:
        require(n<fps*seconds and type(t) in (float,int) and isfinite(t) and abs(n/fps-t)<=.001)
        require(isinstance(im,np.ndarray) and im.dtype==np.uint8 and im.ndim==3 and im.shape[2]==3)
        if shape is None:
            shape=im.shape
            rect=rectangles(zones,shape[1],shape[0])
            stats={key:[0]*seconds for key in rect}
        require(shape==im.shape)
        if n%fps in {0,fps//4,fps//2,3*fps//4,fps-1}:
            for key,sl in rect.items():
                crop=cv.cvtColor(cv.resize(im[sl],(96,64),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY).astype('int16')
                if n%fps==0:
                    prev[key]=crop
                    continue
                delta=crop-prev[key]
                changed=np.abs(delta-np.median(delta))>=16
                count=int((changed.reshape(4,16,6,16).mean((1,3))>=.08).sum())
                stats[key][n//fps]=max(count,stats[key][n//fps])
        n+=1
    require(n==fps*seconds)
    missed={key:[j for j,v in enumerate(votes) if v<2] for key,votes in stats.items() if min(votes)<2}
    return dict(unobserved=missed,counts=stats,decoded=n,qualified=False,release=False,
                state='insufficient_visual_evidence' if missed else 'changes_seen')
