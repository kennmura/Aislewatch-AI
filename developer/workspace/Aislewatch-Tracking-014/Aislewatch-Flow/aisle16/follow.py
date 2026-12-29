"""Product-specific motion and visual correspondence. No person tracking."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import math
import cv2 as cv
import numpy as np

MODELS=Path(__file__).parent/'models'
VIT_HASH='2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d'

def vit(im,b):
    path=MODELS/'vit.onnx'
    if sha256(path.read_bytes()).hexdigest()!=VIT_HASH:raise ValueError('Tracker weights mismatch')
    p=cv.TrackerVit_Params()
    p.net=str(path)
    p.tracking_score_threshold=.15
    tr=cv.TrackerVit_create(p)
    tr.init(im,tuple(map(int,b)))
    return tr

def xyxy(b,im):
    x,y,w,h=map(float,b)
    H,W=im.shape[:2]
    return (x/W,y/H,min(1.,(x+w)/W),min(1.,(y+h)/H))

def pixel(box,im):
    x,y,r,d=box
    if not 0<=x<r<=1 or not 0<=y<d<=1:raise ValueError('Expected normalized left, top, right, bottom')
    H,W=im.shape[:2]
    l,t=round(x*W),round(y*H)
    return l,t,round(r*W)-l,round(d*H)-t

def crop(im,b):
    x,y,w,h=b
    return im[y:y+h,x:x+w]

def center(b):
    x,y,w,h=b
    return x+.5*w,y+.5*h

def dist(a,b):
    return math.dist(center(a),center(b))

def iou(a,b):
    x,y,w,h=a
    X,Y,W,H=b
    i=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return i/max(1e-12,w*h+W*H-i)

def hist(a):
    v=cv.cvtColor(a,cv.COLOR_BGR2HSV)
    return cv.calcHist([v],[0,1],None,[12,4],[0,180,0,256]).reshape(-1)/(a.shape[0]*a.shape[1])

def mse(a,b):
    return float(cv.absdiff(a,b).mean())

def match(im,patch,box,r):
    x,y,w,h=box
    l=max(0,x-r)
    t=max(0,y-r)
    s=im[t:y+h+r,l:x+w+r]
    if min(s.shape[:2])<4 or s.shape[0]<patch.shape[0] or s.shape[1]<patch.shape[1]:return None,0,0
    # Normalization by local energy preserves label color on almost flat surfaces.
    a=cv.matchTemplate(s,patch,cv.TM_CCOEFF_NORMED)
    _,peak,_,(i,j)=cv.minMaxLoc(a)
    a[max(0,j-h//2):j+h//2+1,max(0,i-w//2):i+w//2+1]=-1
    return (l+i,t+j,patch.shape[1],patch.shape[0]),float(peak),float(peak-a.max())

def shift(b,dx,dy,im):
    x,y,w,h=b
    H,W=im.shape[:2]
    return (min(W-w,max(0,x+round(dx))),min(H-h,max(0,y+round(dy))),w,h)

def flow(old,new,b,v):
    """Group usable forward/backward matches by displacement, discard static context."""
    x,y,w,h=b
    L=min(w,h)
    g=cv.cvtColor(old,cv.COLOR_BGR2GRAY)
    a=cv.cvtColor(new,cv.COLOR_BGR2GRAY)
    ys,xs=np.mgrid[.12:.9:6j,.12:.9:6j]
    q=np.stack([x+w*xs,y+h*ys],axis=-1).reshape(-1,2).astype(np.float32)
    corners=cv.goodFeaturesToTrack(g[y:y+h,x:x+w],32,.015,max(2,L*.085))
    if corners is not None:q=np.vstack([q,corners.reshape(-1,2)+np.float32([x,y])])
    size=min(31,max(9,int(L*.45)|1))
    opts=dict(winSize=(size,size),maxLevel=3,criteria=(3,20,.01),minEigThreshold=.00015)
    f,ok,e=cv.calcOpticalFlowPyrLK(g,a,q,None,**opts)
    back,good,_=cv.calcOpticalFlowPyrLK(a,g,f,None,**opts)
    use=(ok[:,0]>0)&(good[:,0]>0)&(np.linalg.norm(back-q,axis=1)<max(2,.10*L))&(e[:,0]<36)
    delta=(f-q)[use]
    if not len(delta):return None,0,0
    z=np.linalg.norm(delta,axis=1)>max(1,L*.045)
    # Prefer a coherent moving interior over a stationary rack showing through.
    moving=float(z.mean())
    if z.sum()>=3 and moving>.13:delta=delta[z]
    d=np.linalg.norm(delta[:,None]-delta[None,:],axis=-1)
    agreeing=d<max(2,.14*L)
    mass=agreeing.sum(1)
    dx,dy=np.median(delta[agreeing[mass.argmax()]],axis=0)
    return shift(b,float(dx),float(dy),new),float(mass.max()/len(q)),moving

def signature(p):
    a=cv.resize(p,(16,16),interpolation=cv.INTER_AREA)
    return (a,hist(p))

def similarity(sig,img):
    a,h=sig
    b,g=img
    return (float(np.minimum(h,g).sum()),1-min(1.,mse(a,b)/100),
            float(cv.matchTemplate(b,a,cv.TM_CCOEFF_NORMED)[0,0]))

def withdrawal(old,new,b):
    """Require loss of an adjacent moving component while product reappears at rest.
    This is a proxy for a departing hand, never a direct human observation.
    """
    x,y,w,h=b
    H,W=new.shape[:2]
    s=max(6,round(max(w,h)*.70))
    areas=[(x+w,y,s,h),(x-s,y,s,h),(x,y-s,w,s),(x,y+h,w,s)]
    delta=cv.absdiff(old,new)
    flags=[]
    for l,t,u,v in areas:
        if l<0 or t<0 or l+u>W or t+v>H:continue
        a=delta[t:t+v,l:l+u]
        flags.append(float((a.max(2)>22).mean()))
    return max(flags,default=0.)

class Follow:
    """One box per observation. Competing proposals never count as several products."""
    def __init__(self,im,b,*,transformer=True):
        x,y,w,h=b
        if min(w,h)<6 or x<0 or y<0 or x+w>im.shape[1] or y+h>im.shape[0]:raise ValueError('Invalid initial product')
        self.base=im
        self.b=self.seed=tuple(b)
        self.im=im
        self.reference=crop(im,b).copy()
        self.sig=signature(self.reference)
        self.tr=vit(im,b) if transformer else None
        self.v=(0.,0.)
        self.missed=0
        self.age=0
        self.shifted=False
        self.evidence=[]
    def step(self,im):
        if im.shape!=self.im.shape:raise ValueError('Camera geometry changed')
        b=self.b
        x,y,w,h=b
        s=math.sqrt(w*h)
        prev=crop(self.im,b)
        shape=signature(prev)
        ref,rf,rm=match(im,self.reference,b,max(30,round(1.75*s)))
        local,lf,lm=match(im,prev,b,max(22,round(1.6*s)))
        f,fs,fm=flow(self.im,im,b,self.v)
        neural=None
        ns=0.
        if self.tr:
            ok,box=self.tr.update(im)
            if ok:
                l,t,a,d=box
                if min(a,d)>=5 and .4*s<=math.sqrt(a*d)<=2*s:
                    neural=shift(b,l+a*.5-x-w*.5,t+d*.5-y-h*.5,im)
                    ns=float(self.tr.getTrackingScore())
        from .motion import foreground
        fg,amount,here=foreground(self.base,self.im,im,b,self.v)
        predicted=shift(b,*self.v,im)
        # Score only visible image hypotheses, never the velocity prediction itself.
        out=[]
        for prop in dict.fromkeys([ref,local,f,neural,fg] if amount>.16 else [ref,local,f,neural]):
            if prop is None:continue
            if dist(prop,b)>max(55,s*2.25):continue
            cand=signature(crop(im,prop))
            h0,a0,c0=similarity(self.sig,cand)
            h1,a1,c1=similarity(shape,cand)
            def agree(q):return 0. if q is None else max(0.,1-dist(prop,q)/(.6*s))
            linked=agree(f)*min(1,fs*4)
            net=agree(neural)*min(1.,ns*2)
            # Correlation alone favors the shelf after the shopper has lifted a packet.
            motion=dist(prop,b)/s
            quality=.23*h0+.15*a0+.14*max(0,c0)+.16*h1+.14*a1+.18*max(0,c1)
            score=quality+.31*linked+.23*net+.13*agree(predicted)
            if f and fm>.18 and fs>=.08 and dist(f,b)>.09*s and motion<.055:score-=.33
            if amount>.16:
                score+=agree(fg)*min(.55,amount*1.15)
                if here<.18 and amount>.21 and motion<.05:score-=.49
            if prop==neural and ns>.24:score+=.15
            if prop==ref and rf>.89 and rm>.055 and a0>.78:score+=.33 if self.shifted else .07
            out.append((score,prop,quality,linked,net,h0,c0,a0))
        self.age+=1
        if not out:
            self.missed+=1
            return None
        out.sort(reverse=True)
        best,q,quality,linked,net,h0,c0,a0=out[0]
        gap=best-max([c[0] for c in out[1:] if dist(c[1],q)>.65*s] or [0.])
        self.evidence=[rf,rm,lf,lm,fs,fm,ns,quality,linked,net,h0,c0,a0,gap]
        conflict=(gap<.038 or (q==ref and rm<.014 and linked<.2 and net<.35))
        relink=(self.missed>0 and rf>.76 and rm>.08 and q==ref and h0>.52 and a0>.56 and not conflict)
        if (quality<.25 or (h0<.16 and a0<.28 and c0<.19) or
            (max(linked,net)<.16 and quality<.44 and amount<.22) or (self.missed and not relink) or conflict):
            self.missed+=1
            return None
        speed=dist(q,b)/s
        dx,dy=q[0]-x,q[1]-y
        self.v=tuple(.8*d+.2*o for d,o in zip((dx,dy),self.v))
        self.shifted=self.shifted or dist(q,self.seed)>.45*s
        edge=withdrawal(self.im,im,q) if speed<.19 else 0.
        self.missed=0
        self.im=im
        self.b=q
        return q,min(.995,.26+quality*.64+.18*max(linked,net)),speed,edge,bool(relink)
