"""Generated frames and local temporary test recordings. No file parameters at the CLI."""
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from edge import markers as m,vision as v
from threading import Event

AREAS=[.04,.08,.26,.84, .70,.08,.26,.84, .385,.60,.23,.32]
A=(.17,.26)
B=(.83,.26)
C=(.17,.48)
D=(.83,.48)
OUT=(.50,.48)
BIN=(.50,.77)
ONE=[A]*8+[(x,.26) for x in (.24,.34,.44,.54,.64,.74)]+[B]*6
TWO=[C]*8+[(.24,.48),(.34,.48),(.44,.50),(.50,.55),(.50,.64),(.50,.72)]+[BIN]*6
BACK=[(.50,.69),(.50,.56),OUT,(.60,.48),(.72,.48),D]+[D]*6
RETURN=[(.74,.26),(.64,.26),(.54,.26),(.44,.26),(.34,.26),(.24,.26)]+[A]*6
KINDS=("ordinary","together","basket_out","basket_return","repick","lost","duplicate","other",
       "pass","still","jump","long")


def schedule(name):
    if name not in KINDS:
        raise ValueError("Generated cases only")
    n=(60 if name=="long" else 12)*v.FPS
    def pad(path):
        return path+[path[-1]]*(n-len(path))
    if name in ("basket_out","basket_return"):
        seq=pad(TWO+([(.5,.65),(.5,.55),OUT] if name=="basket_out" else BACK))
    elif name=="repick":
        seq=pad(ONE+RETURN)
    elif name=="still":
        seq=pad([A])
    elif name=="pass":
        seq=pad([A]*8+[(x,.26) for x in (.24,.34,.44,.54,.64,.73,.81,.88,.76,.65,.55,.50)])
    else:
        seq=pad(ONE)
    extra=pad(TWO+BACK)
    for t,point in enumerate(seq):
        obs=[(7,point)]
        if name in ("together","long"):
            obs.append((27,extra[t]))
        if name in ("lost","duplicate","other","jump") and t==12:
            if name=="lost":
                obs=[]
            if name=="duplicate":
                obs.append((7,(.54,.74)))
            if name=="other":
                obs=[(33,point)]
            if name=="jump":
                obs=[(7,(.49,.79))]
        yield obs


@lru_cache(maxsize=8)
def marker(key):
    aruco=cv.aruco
    return aruco.generateImageMarker(aruco.getPredefinedDictionary(aruco.DICT_4X4_100),key,36)


def frame(obs,i):
    gray=np.full((v.H,v.W),185,dtype=np.uint8)
    # Timing texture external to each code ensures distinct video frames.
    gray[1:6,5+(i%300)*2:8+(i%300)*2]=33
    for tag,(x,y) in obs:
        u,w=round(x*v.W),round(y*v.H)
        gray[w-23:w+23,u-23:u+23]=236
        gray[w-18:w+18,u-18:u+18]=marker(tag)
    return gray.tobytes()+b"\x80"*(v.NBYTES-v.SIZE)


def create(home,name):
    path=home/"generated.mp4"
    v._encode([frame(obs,t) for t,obs in enumerate(schedule(name))],path)
    if not path.exists() or not 0<path.stat().st_size<8*1024*1024:
        raise ValueError("Video generation failed")
    return path


def decode(path):
    frames=list(v._frames(str(path),False,Event()))
    if not 50<=len(frames)<=300:
        raise ValueError("Unsupported test length")
    return frames
