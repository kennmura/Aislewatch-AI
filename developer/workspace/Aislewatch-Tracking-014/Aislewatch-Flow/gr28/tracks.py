"""Generic color components and one-to-one association. No trained artifacts here."""
import math
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
observations=(0,10,20,30,40)
def sample(n):
    return sorted(set(range(0,n,3))|{n-1})

def overlap(a,b):
    if a is None or b is None: return 0.
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter) if inter else 0.

# A detection is center, width, height, Lab average, fill and box.
def blobs(frame):
    lab=cv.cvtColor(cv.GaussianBlur(frame,(3,3),0),cv.COLOR_BGR2Lab)
    l,a,b=cv.split(lab)
    a=a.astype('int16')-128
    b=b.astype('int16')-128
    k=np.ones((3,3),np.uint8)
    used=[]
    for mask in (a>14,a< -13,b>22,b< -15,l<58,l>226):
        mask=cv.morphologyEx(mask.astype('uint8'),cv.MORPH_OPEN,k)
        n,labels,stats,_=cv.connectedComponentsWithStats(mask,8)
        for j in np.flatnonzero((stats[:,4]>44)&(stats[:,4]<3800)):
            if j==0: continue
            x,y,w,h,count=map(int,stats[j])
            if w<6 or h<6 or w>97 or h>97 or count<.26*w*h: continue
            box=[x,y,x+w,y+h]
            if any(overlap(box,v[8])>.78 for v in used): continue
            sl=np.s_[y:y+h,x:x+w]
            col=cv.mean(lab[sl],(labels[sl]==j).astype('uint8'))[:3]
            used.append((x+w/2,y+h/2,w,h,*col,count/(w*h),box))
    return used

def matrix(active,dets,t):
    a=np.array([u[-1][1][:7] for u in active])
    b=np.array([d[:7] for d in dets])
    gap=np.array([t-u[-1][0] for u in active])
    vel=np.array([[(u[-1][1][i]-u[-2][1][i])/(u[-1][0]-u[-2][0]) if len(u)>1 else 0 for i in (0,1)] for u in active])
    diff=(a[:,:2]+vel*np.minimum(2,gap)[:,None]*.7)[:,None,:]-b[:,:2]
    dist=np.linalg.norm(diff,axis=2)
    col=np.linalg.norm((a[:,None,4:7]-b[:,4:7])*[.5,1.,1.],axis=2)
    shape=np.abs(np.log(a[:,None,2:4]/b[:,2:4])).sum(2)
    cost=dist/(9+.45*np.sqrt(a[:,2]*a[:,3])[:,None])+col/24.+shape*.62+(gap[:,None]-1)*.27
    cost[(col>45)|(dist>52)|(shape>2)]=1e5
    return cost

names=('coverage','largest_gap','travel','extent','net','fraction','speed','speed90','accel','still','area','shape','growth','chroma','lum','color_spread','fill','span','visibility')
movement=(2,3,4,5,6,7,8,9)
def summarize(tr,n):
    if len(tr)<6: return
    ix=np.array([t for t,d in tr])
    val=np.array([d[:8] for t,d in tr])
    pos=val[:,:2]
    size=val[:,2:4]
    area=(size[:,0]*size[:,1])**.5
    extent=np.linalg.norm(np.ptp(pos,axis=0))
    if extent<12: return
    gaps=np.diff(ix)
    vel=np.diff(pos,axis=0)/gaps[:,None]
    speed=np.linalg.norm(vel,axis=1)
    travel=(speed*gaps).sum()
    net=np.linalg.norm(pos[0]-pos[-1])
    accel=np.linalg.norm(np.diff(vel,axis=0),axis=1).mean()
    boxes=[None]*n
    for t,d in tr: boxes[t]=d[8]
    features=[len(ix)/n,max(gaps)-1,travel,extent,net,net/(1+travel),speed.mean(),np.percentile(speed,90),accel,
              (speed<1.5).mean(),area.mean(),np.mean(np.abs(np.log(size[:,0]/size[:,1]))),area.std()/area.mean(),
              np.linalg.norm(val[:,5:7]-128,axis=1).mean(),val[:,4].mean(),val[:,4:7].std(0).mean(),val[:,7].mean(),(ix[-1]-ix[0]+1)/n,
              (len(ix)/(ix[-1]-ix[0]+1))]
    return dict(boxes=boxes,complete=len(ix)==n,features=list(map(float,features)),
                rule=float(net*len(ix)/n/(1+accel*.15)))

def proposals(frames):
    active=[]; done=[]
    for t,im in enumerate(frames):
        dets=blobs(im)
        old=[a for a in active if t-a[-1][0]>4]
        done.extend(old)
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
