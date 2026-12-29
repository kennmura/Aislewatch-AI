"""Symmetric crop similarity features and inert numerical tree inference."""
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from edge.pilot_features import infer
from .follow import hist
def desc(img):
    im=cv.resize(img,(20,20),interpolation=cv.INTER_AREA)
    lab=cv.cvtColor(im,cv.COLOR_BGR2Lab).astype('float32')
    g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    return (hist(im),lab.mean((0,1)),lab.std((0,1)),np.sort(lab.reshape(-1,3),axis=0)[[30,110,210,300,370]],lab,g)
def pair(a,b):
    p,q=a[4],b[4]
    D=np.abs(p-q)
    c=cv.matchTemplate(a[5],b[5],cv.TM_CCOEFF_NORMED)[0,0]
    return [np.minimum(a[0],b[0]).sum(),*np.abs(a[1]-b[1]),*np.abs(a[2]-b[2]),*np.abs(a[3]-b[3]).mean(0),*D.mean((0,1)),*D[5:15,5:15].mean((0,1)),c]
@lru_cache(1)
def load():
    with np.load(Path(__file__).parent/'models/link.npz',allow_pickle=False) as f:
        return f['links']
def predict(features):
    return infer(load(),features)[:,1]
