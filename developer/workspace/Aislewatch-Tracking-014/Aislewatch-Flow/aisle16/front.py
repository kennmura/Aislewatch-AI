"""Optional overhead-front end. Calibrate a clear shelf above the aisle.

Only use on fixed downward cameras with a clear neutral startup frame. The
leading foreground contour is a proposal region. It cannot prove a pickup.
A linked textured patch must travel outward after a reach. A return requires
a separate observed release from the item tracker.
"""
import cv2 as cv
import numpy as np
from .follow import crop,dist,center
from .pairs import pair,desc,predict

class Front:
    def __init__(self,im,shelves):
        h,w=im.shape[:2]
        self.size=max(14,round(min(h,w)*.072))
        self.ranges=shelves
        self.base=im.copy()
        self.history=[]
        self.bottom=max(t+h for x,t,w,h in shelves.values())
        self.x1=min(x for x,t,w,h in shelves.values())
        self.x2=max(x+w for x,t,w,h in shelves.values())
        self.reset()
    def reset(self):
        self.deep=None
        self.before=None
        self.count=0
        self.short=[]
        self.run=None
    def tip(self,im):
        h,w=im.shape[:2]
        s=self.size
        limit=min(h,self.bottom+int(3.5*s))
        left,right=self.x1,self.x2
        a=im[:limit,left:right]
        b=self.base[:limit,left:right]
        diff=cv.absdiff(cv.GaussianBlur(a,(7,7),0),cv.GaussianBlur(b,(7,7),0))
        # Reject global brightness drift and isolated changes in inventory.
        fg=(diff.mean(2)>np.clip(np.median(diff[::6,::6])*2.3+24,26,65)).astype('uint8')
        fg=cv.morphologyEx(fg,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
        fg=cv.morphologyEx(fg,cv.MORPH_CLOSE,np.ones((11,11),np.uint8))
        num,mask,stats,_=cv.connectedComponentsWithStats(fg)
        best=None
        for i,(x,y,u,v,n) in enumerate(stats[1:],1):
            if n<s*s*.5 or y+v<self.bottom+s*.18 or v<s*.55 or u<s*.24:continue
            if y<2 and u>4*s:continue
            top=mask[y:y+int(.58*s),x:x+u]==i
            if top.sum()<.045*s*s:continue
            cx=int(x+left+np.median(np.where(top)[1]))
            if best is None or y<best[1]:best=(cx,int(y))
        if best is None:return None
        x,y=best
        b=(int(np.clip(x-s//2,0,w-s)),int(np.clip(y,0,h-s)),s,s)
        return b
    def step(self,t,im):
        b=self.tip(im)
        if b is None:
            if self.run is not None and t-self.run>.30:self.reset()
            return
        s=self.size
        x,y=center(b)
        y=b[1]
        if self.run is not None and (t-self.run>.31 or abs(self.short[-1][1][0]-b[0])>s*3.7):
            self.reset()
        self.run=t
        data=(t,b,im)
        self.short.append(data)
        if len(self.short)>10:self.short.pop(0)
        if y>self.bottom+s*.2 and self.deep is None:
            self.before=desc(crop(im,b))
        if y<self.bottom:
            self.count+=1
            if self.deep is None or y<self.deep[1][1]:self.deep=data
        if not self.deep:return
        if t-self.deep[0]>4.5:
            self.reset()
            return
        if y<self.bottom-.10*s or y-self.deep[1][1]<s*.64:return
        if self.count<2 or len(self.short)<3:return
        # Locate the last shelf contact and emerging patch, unaffected by the
        # width of the shopper's torso. Large jumps do not bridge occlusions.
        origin=next((d for d in reversed(self.short[:-1]) if d[1][1]<self.bottom-.12*s),None)
        if origin is None or t-origin[0]>.41 or dist(origin[1],b)>s*2.25:
            self.reset()
            return
        u,v=origin[0:2]
        p=crop(origin[2],v)
        q=crop(im,b)
        a,z=desc(p),desc(q)
        agree=float(predict([pair(a,z)])[0])
        texture=float(cv.Canny(z[5],48,118).mean()/255)
        difference=1. if self.before is None else float(1-predict([pair(self.before,z)])[0])
        key=max(self.ranges,key=lambda k:overlap(v,self.ranges[k]))
        entry=overlap(v,self.ranges[key])/(s*s)
        depth=(self.bottom-self.deep[1][1])/s
        self.reset()
        if entry<.055 or not (.34<=agree and texture>=.075 and (difference>.16 or texture>.22)):return
        return u,origin[2],v,key,min(.99,.55+.36*agree+.12*texture),b,depth
def overlap(a,b):
    x,y,w,h=a
    u,v,c,d=b
    return max(0,min(x+w,u+c)-max(x,u))*max(0,min(y+h,v+d)-max(y,v))
