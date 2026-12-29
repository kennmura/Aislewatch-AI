import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from .tracks import matrix,summarize

def regions(im):
    lab=cv.cvtColor(cv.GaussianBlur(im,(3,3),0),cv.COLOR_BGR2Lab)
    kernel=np.ones((3,3),np.uint8)
    l,a,b=cv.split(cv.morphologyEx(lab,cv.MORPH_GRADIENT,kernel))
    edge=((l>24)|(a>10)|(b>10)).astype(np.uint8)
    inner=cv.morphologyEx(1-edge,cv.MORPH_OPEN,kernel)
    n,labels,stats,_=cv.connectedComponentsWithStats(inner,8)
    out=[]
    for j in np.flatnonzero((stats[:,4]>=40)&(stats[:,4]<3700)):
        if j==0: continue
        x,y,w,h,count=map(int,stats[j])
        if min(w,h)<5 or max(w,h)>94 or count<.32*w*h: continue
        sl=np.s_[y:y+h,x:x+w]
        color=cv.mean(lab[sl],(labels[sl]==j).astype('uint8'))[:3]
        box=[max(x-1,0),max(y-1,0),min(x+w+1,320),min(y+h+1,200)]
        out.append((x+w/2,y+h/2,w+2,h+2,*color,count/(w*h),box))
    return out

def additional(frames):
    active=[]; done=[]
    for t,im in enumerate(frames):
        dets=regions(im)
        done.extend(a for a in active if t-a[-1][0]>4)
        active=[a for a in active if t-a[-1][0]<=4]
        used=set()
        if active and dets:
            cost=matrix(active,dets,t)
            rows,cols=linear_sum_assignment(np.c_[np.where(cost<3,cost,1e5),np.full((len(active),len(active)),3.)])
            for i,j in zip(rows,cols):
                if j<len(dets):
                    active[i].append((t,dets[j]))
                    used.add(j)
        active.extend([[(t,d)] for j,d in enumerate(dets) if j not in used])
    return [c for tr in done+active if (c:=summarize(tr,len(frames)))]
