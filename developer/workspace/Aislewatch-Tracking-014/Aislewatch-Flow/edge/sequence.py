"""Experimental seven-second scene-level handling score. No person identifier or decision."""
from collections import deque
import json
from math import dist
from pathlib import Path
import numpy as np

WINDOW=35
MINIMUM=20
THRESHOLD=.60
CALIBRATION=[.48,.33,.31,.55]
MODEL=Path(__file__).with_name("handling.json")


def sample(poses,bags,zone):
    """Keep normalized interaction features. No absolute person location is retained."""
    x,y,w,h=zone
    observed=(0,)*17
    for center,size,hip,wrists in poses:
        hands=[p for p in wrists if p is not None]
        if not hands:
            continue
        hipdist=min(dist(p,hip)/size for p in hands)
        torso=min(dist(p,center)/size for p in hands)
        together=len(hands)==2 and dist(*hands)<.65*size
        shelf=any(x<=p[0]*9/16<=x+w and y<=p[1]<=y+h for p in hands)
        reach=max(dist(p,center)/size for p in hands)
        bag=any(bx<=p[0]<=bx+bw and by<=p[1]<=by+bh for bx,by,bw,bh in bags for p in hands)
        down=max((p[1]-hip[1])/size for p in hands)
        high=any(p[1]<center[1] and dist(p,center)<.55*size for p in hands)
        # Prefer a hand in the watch area. Signals can come from different
        # people in successive frames, hence this is only a scene cue.
        observed=max(observed,(1,shelf,hipdist<.5,torso<.5,together,len(hands)==2,reach>.9,reach>1.15,
                            bag,bool(bags),down>.15,down<-.35,high,min(hipdist,1.5),min(torso,1.5),
                            min(reach,1.5),max(-1,min(down,1))))
    return observed


def summarize(frames):
    a=np.asarray(frames,dtype=float)
    if a.ndim!=2 or a.shape[1]!=17 or len(a)<MINIMUM:
        raise ValueError("A sequence needs at least 20 valid samples.")
    groups=np.array([a[i:i+5].mean(0) for i in range(0,len(a)-4,2)])
    transitions=[any(a[i,u] and a[i+1:i+16,j].any() for i in range(len(a)))
                 for u in (1,6,7) for j in (2,3,4,8)]
    return np.r_[a.mean(0),a.std(0),np.abs(np.diff(a,axis=0)).mean(0),groups.max(0),transitions]


def score(frames,model):
    a=np.asarray(frames,dtype=float)
    if len(a)<MINIMUM or a[:,0].sum()<8 or not a[:,1].any():
        return None
    values=(summarize(a)-model["mean"])/model["scale"]
    return float(.5+values@model["weights"])


class Sequence:
    def __init__(self,zone,model=None):
        self.zone=zone
        self.rows=deque(maxlen=WINDOW)
        self.model=model if model is not None else json.loads(MODEL.read_text())
        self.last=-100

    def observe(self,poses,bags,tick):
        self.rows.append(sample(poses,bags,self.zone))
        if (tick+1)%5 or tick-self.last<7*5:
            return False
        value=score(self.rows,self.model)
        if value is None or value<THRESHOLD:
            return False
        self.last=tick
        return True
