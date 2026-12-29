"""Limit high-detail components by recent changes, independent of annotations."""
import numpy as np
import cv2 as cv
from arms34.track import detect,scale,overlap,blobs,regions

def native_box(d,w,h):
    x,y,a,b=d[:4]
    return max(0,int(x-a/2)),max(0,int(y-b/2)),min(w,int(x+a/2)),min(h,int(y+b/2))
class Local:
    def __init__(self):
        self.prev=None
        self.heat=None
        self.n=self.added=self.peak=0
    def __call__(self,engine,frame):
        lab,original=detect(engine,frame)
        h,w=frame.shape[:2]
        if self.prev is None:
            self.prev=lab[:,:,0].copy()
            self.heat=np.zeros(self.prev.shape,np.float32)
        y=lab[:,:,0]
        diff=cv.absdiff(y,self.prev)
        self.prev=y.copy()
        self.heat=np.maximum(self.heat*.90,np.maximum(diff.astype(np.float32)-9,0))
        self.n+=1
        if self.heat.max()<1:return lab,original
        a=cv.integral(self.heat,sdepth=cv.CV_64F)
        def weight(box):
            l,t,r,d=box
            return (a[d,r]-a[t,r]-a[d,l]+a[t,l])/((d-t)*(r-l))**.68
        candidates={}
        for d in blobs(frame)+regions(frame):
            box=scale(native_box(d,w,h),w,h)
            merit=weight(box)*d[7]
            if merit>0:candidates[box]=max(candidates.get(box,0),merit)
        pool=set(map(tuple,original));extra=[]
        for box in sorted(candidates,key=lambda b:(-candidates[b],b)):
            if box not in pool and all(overlap(box,other)<.65 for other in extra):
                extra.append(box)
                if len(extra)>=24:break
        self.added+=len(extra)
        self.peak=max(self.peak,len(extra))
        return lab,original+extra
