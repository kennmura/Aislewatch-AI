"""Procedural unit fixtures only. No images, prompts or model inputs imported."""
import numpy as np
import cv2 as cv

def scene(seed):
    r=np.random.default_rng(seed)
    I=r.integers
    def color(): return tuple(map(int,I(12,239,3)))
    bg=np.full((200,320,3),I(110,213),np.uint8)
    def obj(im,c,size,hue,kind):
        a,b=map(int,c)
        w,h=map(int,size)
        if kind:
            cv.ellipse(im,(a,b),(w,h),0,0,360,hue,-1)
        else:
            cv.rectangle(im,(a-w,b-h),(a+w,b+h),hue,-1)
        return [a-w,b-h,a+w+1,b+h+1]
    for j in range(I(2,10)):
        obj(bg,I([0,0],[320,200]),I(6,23,2),color(),I(2))
    start=I([35,35],[285,165])
    stop=I([35,35],[285,165])
    while np.linalg.norm(stop-start)<68:
        stop=I([35,35],[285,165])
    side=r.choice([-1,1])
    hue=color()
    hand=int(I(9,75))
    dims=I(7,19,2)
    kind=I(2)
    if I(2): obj(bg,I([30,30],[290,170]),dims,hue,kind)
    if I(3)==0: hue=(hand,)*3
    waiting=int(I(3,15))
    end=int(I(26,40))
    height=I(-40,41)
    positive=I(4)!=0
    grip=color() if I(6)==0 else (hand,)*3
    tilt=float(r.uniform(-.45,.45))
    frames=[]; truth=[]
    for t in range(41):
        w=np.clip((t-waiting)/(end-waiting),0.,1.)
        p=start+(stop-start)*w+[0.,4*w*(1-w)*height]
        im=bg.copy()
        target=None
        if positive:
            tone=tuple(map(int,np.clip(np.array(hue)*(1+tilt*w),0,255)))
            target=obj(im,p,dims,tone,kind)
        x,y=map(int,p)
        reach=side*int(dims[0]+7+max(0,waiting-t)*6+max(0,t-end)*5)
        cv.line(im,(x+reach,y),(x+reach+side*76,y+56),grip,16)
        obj(im,(x+reach,y),(10,17),grip,True)
        if seed%3==0:
            cv.line(im,(x+reach,y+8),(x+reach-13*side,y+10),grip,6)
        frames.append(im);truth.append(target)
    return frames,truth
