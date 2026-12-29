"""Bounded MSER and shared Hungarian assignment on unmodified source frames."""
import numpy as np
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from gr28.tracks import overlap, matrix,summarize,blobs
from gr28.edges import regions
from path29.graph import fused

def extractor():
    # Same pixel area envelope as the original color extractor.
    return cv.MSER_create(5,44,3800)

def candidates(engine,image):
    if image.shape!=(200,320,3) or image.dtype!=np.uint8:raise ValueError('geometry')
    lab=cv.cvtColor(cv.GaussianBlur(image,(3,3),0),cv.COLOR_BGR2Lab)
    pool=[]
    for axis,channel in enumerate(cv.split(lab)):
        pts,boxes=engine.detectRegions(channel)
        if len(boxes)!=len(pts):raise ValueError('region count')
        for j,rect in enumerate(boxes):
            x,y,w,h=map(int,rect)
            area=len(pts[j]);box=[x,y,x+w,y+h]
            if min(w,h)<6 or max(w,h)>97 or not 44<=area<=3800 or area<.26*w*h:continue
            # Prefer compact, well-separated regions. Estimate local color contrast
            # against an exterior ring using four narrow strips.
            lo=max(0,x-2);hi=min(320,x+w+2);top=max(0,y-2);end=min(200,y+h+2)
            inner=lab[y:y+h,x:x+w]
            outer=lab[top:end,lo:hi]
            inner_mean=np.asarray(cv.mean(inner)[:3])
            rim=(np.asarray(cv.mean(outer)[:3])*outer.shape[0]*outer.shape[1]-inner_mean*w*h)/(outer.shape[0]*outer.shape[1]-w*h)
            delta=np.linalg.norm((inner_mean-rim)*[.6,1,1])
            fill=area/(w*h)
            merit=float(delta*(fill**.5)*(min(w,h)/max(w,h))**.25)
            pool.append((merit,box,axis,pts[j],fill))
    keep=[]
    for _,box,axis,points,fill in sorted(pool,key=lambda z:(-z[0],z[1],z[2])):
        if any(overlap(box,t[8])>.6 for t in keep):continue
        l,t,r,b=box
        mean=lab[points[:,1],points[:,0]].mean(0)
        keep.append(((l+r)/2,(t+b)/2,r-l,b-t,*mean,fill,box))
        if len(keep)==32:break
    return keep

def link(layers):
    active=[];done=[]
    for t,dets in enumerate(layers):
        done.extend(a for a in active if t-a[-1][0]>4)
        active=[a for a in active if t-a[-1][0]<=4]
        used=set()
        if active and dets:
            cost=matrix(active,dets,t)
            row,col=linear_sum_assignment(np.c_[np.where(cost<3,cost,1e5),np.full((len(active),len(active)),3.)])
            for i,j in zip(row,col):
                if j<len(dets):
                    active[i].append((t,dets[j]));used.add(j)
        active.extend([[(t,d)] for j,d in enumerate(dets) if j not in used])
    return [s for tr in done+active if (s:=summarize(tr,len(layers)))]

def predict(frames):
    if len(frames)!=41:raise ValueError('window')
    engine=extractor()
    color=[];edges=[];extra=[];shared=[]
    for im in frames:
        c=blobs(im);e=regions(im);x=candidates(engine,im)
        color.append(c);edges.append(e);extra.append(x);shared.append(fused(fused(c,e),x))
    old=link(color)+link(edges)
    alt=link(extra)
    layers={}
    for k,v in [('base',[c+e for c,e in zip(color,edges)]),('mser',extra),('shared',shared)]:
        layers[k]=[[d[8] for d in row] for row in v]
    return dict(base=old,mser=alt,more=old+alt,shared=link(shared)),layers
