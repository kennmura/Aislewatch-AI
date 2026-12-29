"""Independent, generated input for the exposure experiment. Never open a supplied video."""
from route31 import clips as c
from edge import vision as v,markers as m
from threading import Event
from tempfile import TemporaryDirectory
from pathlib import Path
from hashlib import sha256
from dataclasses import dataclass
import cv2 as cv
import numpy as np

ROLES={
    "fit":(47115,range(0,48),(19,35,60,106,191)),
    "dev":(61363,range(48,70),(26,150)),
    "audit":(80757,range(70,100),(22,51,177)),
}
SCENES=("shelf","shelf","basket","basket","gap","exchange","duplicate","in_hand","stationary","empty")
N=34

@dataclass
class Sequence:
    role:str
    index:int
    tag:int
    name:str
    digest:str
    frames:list
    truth:list

def draw(role,index):
    seed,ids,levels=ROLES[role]
    if type(index) is not int or not 0<=index<len(levels)*len(SCENES):
        raise ValueError("Bad fixture index")
    rng=np.random.default_rng([seed,index])
    name=SCENES[index%len(SCENES)]
    level=levels[index//len(SCENES)]
    delta=int(level*rng.uniform(.86,1.14))
    tag=ids[index%len(ids)]
    new=ids[(index+11)%len(ids)]
    edge=int(rng.choice([30,36,42]))
    y_shift=rng.uniform(-.026,.026)
    x_shift=rng.uniform(-.011,.011)
    base=int(rng.integers(17,238-delta))
    smooth=rng.uniform(.34,1.16)
    texture=rng.normal(.50,.11,(12,20)).astype(np.float32)
    field=cv.resize(texture,(v.W,v.H),interpolation=cv.INTER_CUBIC)
    field=np.uint8(np.clip(base+field*delta,16,235))
    def square(key):
        return cv.aruco.generateImageMarker(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_100),key,edge)
    codes={key:np.uint8(base+(square(key)>0)*delta) for key in (tag,new)}
    path=c.ONE
    if name=="basket":
        path=c.TWO+c.BACK
    if name=="in_hand":
        path=[(.45,.26)]*8+c.ONE[10:]
    if name=="stationary":
        path=[c.A]
    truth=[]
    buffer=[]
    amplitude=float(rng.uniform(.25,2.25))
    for t in range(N):
        x,y=path[min(t,len(path)-1)]
        points=[(tag,x,y)]
        if name=="empty" or (t==12 and name=="gap"):
            points=[]
        if name=="exchange" and t>=12:
            points=[(new,x,y)]
        if name=="duplicate" and t==12:
            points.append((tag,.17,.76))
        fig=field.copy()
        expected=[]
        for key,px,py in points:
            u=round(v.W*(px+x_shift)+rng.integers(-1,2))
            w=round(v.H*(py+y_shift)+rng.integers(-1,2))
            h=edge//2
            margin=h+6
            fig[w-margin:w+margin,u-margin:u+margin]=base+delta
            fig[w-h:w+h,u-h:u+h]=codes[key]
            expected.append((key,u-.5,w-.5))
        # Moving clutter outside the product. No timing or label channel to the model.
        z=int(rng.integers(3,v.W-70))
        fig[4:16,z:z+60]=base+int(.6*delta)
        a=cv.GaussianBlur(fig,(7,7),smooth)
        noise=rng.normal(0,amplitude,(v.H,v.W)).astype(np.float32)
        a=np.uint8(np.clip(a+noise,16,235))
        truth.append(expected)
        buffer.append(a.tobytes()+b"\x80"*(v.NBYTES-v.SIZE))
    return tag,name,buffer,truth


def sequence(role,index):
    tag,name,frames,truth=draw(role,index)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"exposure.mp4"
        v._encode(frames,path)
        decoded=list(v._frames(str(path),False,Event()))
        if len(decoded)!=N or any(len(x)!=v.NBYTES for x in decoded):
            raise ValueError("Could not generate complete fixture")
        return Sequence(role,index,tag,name,sha256(b"".join(decoded)).hexdigest(),decoded,truth)
