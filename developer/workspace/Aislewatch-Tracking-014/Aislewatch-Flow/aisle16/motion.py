"""Optical hypotheses on shelf foreground. Failure never indicates an empty shop."""
from .follow import *
from .pairs import desc,predict,pair
from .placement16 import Zone,Placement
from collections import deque,Counter
import time
def roi(b,im,r):
    H,W=im.shape[:2]
    x,y,w,h=b
    return max(0,x-r),max(0,y-r),min(W,x+w+r),min(H,y+h+r)

def foreground(base,old,im,b,v):
    """Measure changed pixels biased toward the leading part of a separating object."""
    x,y,w,h=b
    s=math.sqrt(w*h)
    l,t,r,d=roi(b,im,round(s*1.8))
    target=im[t:d,l:r]
    delta=cv.absdiff(old[t:d,l:r],target).max(2)
    fg=cv.absdiff(base[t:d,l:r],target).max(2)
    mask=np.minimum(1.,np.maximum(0.,(fg.astype(np.float32)-15.)/46.))
    mask*=.45+.55*np.minimum(1.,delta.astype(np.float32)/48.)
    a=cv.boxFilter(mask,-1,(max(3,int(w*.77)),max(3,int(h*.77))))
    X=x+.5*w-l
    Y=y+.5*h-t
    # Bound search in product widths so a second customer's sleeve cannot pull a track across frame.
    yy,xx=np.ogrid[:d-t,:r-l]
    distance=((xx-X-.90*v[0])/w)**2+((yy-Y-.90*v[1])/h)**2
    score=a*np.exp(-distance*.66)
    _,peak,_,(u,z)=cv.minMaxLoc(score)
    return shift(b,u-X,z-Y,im),peak,float(a[min(a.shape[0]-1,int(Y)),min(a.shape[1]-1,int(X))])

def stable_boxes(baseline,shelves,scale):
    """Propose recurring package outlines before any lift, regardless of motion."""
    outlines=[]
    for key,b in shelves.items():
        if min(b[2:])<6:continue
        g=cv.cvtColor(crop(baseline,b),cv.COLOR_BGR2GRAY)
        edges=cv.Canny(g,30,85)
        edges=cv.morphologyEx(edges,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for c in cv.findContours(edges,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(c)
            fill=cv.contourArea(c)/(w*h)
            if min(w,h)<max(8,scale*.029) or max(w,h)>.24*scale or max(w,h)>min(h,w)*3 or fill<.44:continue
            q=(b[0]+x,b[1]+y,w,h)
            outlines.append((fill*math.sqrt(w*h),key,q))
    ret=[]
    for a,name,q in sorted(outlines,reverse=True):
        if not any(iou(q,b)>.65 for _,b in ret):ret.append((name,q))
        if len(ret)>=96:break
    return ret

def proposals(base,prev,im,shelves,outlines):
    H,W=im.shape[:2]
    scale=min(W,H)
    g0=cv.cvtColor(prev,cv.COLOR_BGR2GRAY)
    g1=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    changed=(cv.absdiff(g0,g1)>19).astype('uint8')
    if int(changed.sum())<36:return []
    old=cv.absdiff(base,prev).max(2)
    todo=[]
    for k,b in outlines:
        if crop(changed,b).mean()>.21 and np.mean(crop(old,b)>26)<.25:todo.append((k,b,1.))
    # Independent seeds from motion of details that previously belonged to stock.
    p_mask=np.zeros_like(g0)
    for b in shelves.values():crop(p_mask,b)[:]=255
    p_mask[(old>26)|(changed==0)]=0
    corners=cv.goodFeaturesToTrack(g0,160,.018,max(4,scale*.017),mask=p_mask)
    if corners is not None:
        p=corners.reshape(-1,2)
        kw=dict(winSize=(17,17),maxLevel=3,criteria=(3,15,.01))
        q,ok,e=cv.calcOpticalFlowPyrLK(g0,g1,p,None,**kw)
        back,st,_=cv.calcOpticalFlowPyrLK(g1,g0,q,None,**kw)
        d=q-p
        speed=np.linalg.norm(d,axis=1)
        good=(ok[:,0]>0)&(st[:,0]>0)&(speed>max(1.8,.006*scale))&(e[:,0]<28)&(np.linalg.norm(p-back,axis=1)<2.6)
        for i in np.where(good)[0]:
            close=good&(np.linalg.norm(d-d[i],axis=1)<max(2.5,.008*scale))&(np.linalg.norm(p-p[i],axis=1)<.095*scale)
            if close.sum()<2:continue
            pts=p[close]
            x,y=pts.mean(axis=0)
            size=int(np.clip(np.ptp(pts,axis=0).max()+scale*.026,.04*scale,.135*scale))
            b=(round(x-size/2),round(y-size/2),size,size)
            if min(b[:2])<0 or b[0]+size>=W or b[1]+size>=H or (crop(old,b)>30).mean()>.46:continue
            key=next((k for k,(a,t,w,h) in shelves.items() if a<x<a+w and t<y<t+h),None)
            if key and not any(iou(b,z)>.45 for _,z,_ in todo):todo.append((key,b,0.))
    candidates=[]
    for key,b,outlined in todo[:16]:
        x,y,w,h=b
        # A strong vertical change spanning the scene indicates a door rather than a single package.
        if changed[:,x:x+w].mean(0).max()>.55:continue
        patch=crop(prev,b)
        s=math.sqrt(b[2]*b[3])
        if cv.cvtColor(patch,cv.COLOR_BGR2GRAY).std()<8:continue
        q,peak,margin=match(im,patch,b,max(21,round(2.15*s)))
        if q is None or peak<.49 or margin<.023 or dist(q,b)<max(1.8,.075*s):continue
        if mse(crop(im,q),crop(im,b))<12:continue
        if mse(crop(base,q),crop(im,q))<11:continue
        candidates.append((key,b,q,peak,margin,outlined))
    if not candidates:return []
    feat=[pair(desc(crop(prev,b)),desc(crop(im,q))) for _,b,q,*_ in candidates]
    result=[]
    for score,(k,b,q,pk,mg,outlined) in zip(predict(feat),candidates):
        if score<.44 or (score<.72 and pk<.68):continue
        value=.4*score+.4*pk+.1*min(1,mg*4)+.1*outlined
        result.append((float(value),k,b,q,float(pk),float(score)))
    return sorted(result,reverse=True)
