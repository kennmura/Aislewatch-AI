"""Numerical crop and causal motion features. No external checkpoints or pickle."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2

KINDS=('background','product','hand','basket','cart','bag','door')
PHASES=('idle','departure','carry','return','deposit','held')
MODEL=Path(__file__).with_name("pilot15.npz")

def descriptor(im):
    """Shape, color distribution, texture and spatial gradients, prior to pooling."""
    if im is None or min(im.shape[:2])<2:raise ValueError("Empty crop")
    h,w=im.shape[:2]
    a=cv2.resize(im,(20,20),interpolation=cv2.INTER_AREA)
    b=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)
    g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    dx,dy=[cv2.absdiff(cv2.Sobel(g,cv2.CV_16S,*d),0) for d in ((1,0),(0,1))]
    values=[min(4,w/h),g.mean(),g.std(),b[:,:,1].mean(),b[:,:,1].std()]
    for p in (dx,dy):
        values.extend((p.mean(),p.std(),(p>85).mean(),p.max()))
        values.extend(cv2.resize(p.astype('float32'),(3,3),interpolation=cv2.INTER_AREA).ravel())
    values.extend(cv2.calcHist([b],[0,1],None,[8,3],[0,180,0,256]).ravel()/400)
    values.extend((cv2.resize(g,(4,4),interpolation=cv2.INTER_AREA).astype('float32')-g.mean()).ravel())
    return np.asarray(values,dtype='float32')

def temporal(history):
    # Relative speeds, occupancy, hand association, observed time, recent variation.
    h=np.array(history[-6:],dtype='float32')
    return np.concatenate((h[-1],h[0],h.mean(0),h.max(0),h[-1]-h[0]))

def export(forest,prefix,bank):
    # Plain arrays permit inference with NumPy. No arbitrary object deserialization.
    ts=[t.tree_ for t in forest.estimators_]
    size=max(t.node_count for t in ts)
    class_count=forest.n_classes_
    x=np.zeros((len(ts),size,4+class_count),dtype=np.float32)
    for row,t in zip(x,ts):
        row[:t.node_count,:4]=np.stack((t.children_left,t.children_right,t.feature,t.threshold),axis=1)
        prob=t.value[:,0]
        row[:t.node_count,4:]=prob/np.maximum(1e-9,prob.sum(axis=1,keepdims=True))
    bank[prefix]=x

@lru_cache(maxsize=2)
def weights(filename=MODEL):
    with np.load(filename,allow_pickle=False) as z:
        if tuple(z['classes'])!=KINDS or tuple(z['phases'])!=PHASES:raise ValueError("Model label order mismatch")
        return {n:z[n] for n in z.files}

def infer(forest,features):
    f=np.asarray(features,np.float32).reshape(len(features),-1)
    a=np.arange(len(forest))[None,:]
    b=np.arange(len(f))[:,None]
    node=np.zeros((len(f),len(forest)),dtype=np.int32)
    for _ in range(16):
        row=forest[a,node]
        left,right,key,cut=(row[:,:,i] for i in range(4))
        if np.all(left<0):break
        node=np.where(left<0,node,np.where(f[b,key.astype(int)]<=cut,left,right)).astype(np.int32)
    else:raise ValueError('Invalid model depth')
    return row[:,:,4:].mean(1)
