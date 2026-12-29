"""C18, offline overhead contact reversals without person identity or alerts."""
from threading import Event
import cv2 as cv
import numpy as np
from aisle17.temporal import Surface

U = 20
RATE = 15


def describe(img,mask):
    """Foreground texture within one item diameter of the frontmost point."""
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    edge = cv.Canny(gray,40,105)>0
    bgr = img.astype(np.float32)
    med = np.median(bgr[mask],axis=0) if mask.any() else np.zeros(3)
    delta = np.abs(bgr-med).max(2)
    sat = cv.cvtColor(img,cv.COLOR_BGR2HSV)[:,:,1]
    gray32 = gray.astype(np.float32)
    lap = np.abs(cv.Laplacian(cv.GaussianBlur(gray32,(3,3),0),cv.CV_32F))
    high = bgr.max(2)
    low = bgr.min(2)
    feats = []
    for region in (np.s_[:, :], np.s_[2:-3,4:-4]):
        active = mask[region]
        if not np.any(active):
            feats.extend([0.]*16)
            continue
        g = gray[region][active]
        s = sat[region][active]
        d = delta[region][active]
        rgb = bgr[region][active]
        feats.extend([active.mean(),g.std(),s.std(),*rgb.std(0),np.mean(edge[region][active]),
                      lap[region][active].mean(),(g>205).mean(),(g<55).mean(),
                      (s>160).mean(),(d>45).mean(),(d>75).mean(),
                      (high[region][active]-low[region][active]).std(),
                      (rgb[:,0]-rgb[:,2]).std(),(rgb[:,1]-rgb[:,2]).std()])
    return np.asarray(feats,dtype=np.float32)


def probability(xt,model):
    z = (np.asarray(xt)-model["mean"])/model["scale"]@model["coef"] + model["intercept"]
    return 1/(1+np.exp(-np.clip(z,-50.,50.)))


def transition(before,after):
    return after*(1-before)


def labels(before,after,cut):
    return dict(before=float(before),after=float(after),outgoing=bool(after>=.50),
                gain=bool(after>before),score=float(transition(before,after)),
                temporal=bool(transition(before,after)>=cut))


class Crossings:
    def __init__(self,base,shelves):
        front = Surface(base,shelves)
        self.shape = base.shape
        self.width = round(front.w*U/front.size)
        if not U*2 < self.width <= 1152:
            raise ValueError("Unsupported shelf")
        x = np.linspace(0,front.w-1,self.width,dtype=np.float32)
        bottom = front.lip[x.round().astype(int)]
        self.valid = (bottom>0)&(bottom+front.size*3<front.h)
        y = np.arange(-U,3*U)[:,None]
        self.my = (bottom+y*front.size/U).astype("f")
        self.mx = np.broadcast_to(x,self.my.shape).copy()
        self.neutral = cv.remap(base,self.mx,self.my,cv.INTER_LINEAR)
        self.images,self.masks,self.times,self.lines = [],[],[],[]

    def step(self,t,frame):
        if len(self.times)>=2400 or frame.shape!=self.shape or not np.isfinite(t):
            raise ValueError("Invalid camera geometry or session")
        if self.times and abs((t-self.times[-1])-1/RATE)>1e-4:
            raise ValueError("Incomplete input")
        image = cv.remap(frame,self.mx,self.my,cv.INTER_LINEAR)
        diff = cv.GaussianBlur(cv.absdiff(image,self.neutral),(3,3),0).max(2)
        mask = (diff>np.clip(22+2*np.median(diff[::6,::6]),28,68)).astype(np.uint8)
        mask[:,~self.valid] = 0
        mask = cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask = cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        self.times.append(t)
        self.images.append(image)
        self.masks.append(mask)
        # Contact with connected support toward the store aisle.
        self.lines.append((mask[U-1:U+5].sum(0)>=3)&(mask[U+5:U+12].sum(0)>=3))

    def depart(self,start,x,direction):
        centers = []
        missing = 0
        for i in range(start+direction,start+12*direction,direction):
            if not 0<=i<len(self.times):
                break
            left,right = max(0,x-U),min(self.width,x+U+1)
            m = self.masks[i][U:U*3,left:right]
            rows = np.flatnonzero(m.sum(1)>=U*.25)
            if not len(rows):
                missing += 1
                if missing>=3:
                    break
                continue
            top = int(rows[0])
            if top>=U*1.9:
                break
            cols = np.nonzero(m[top:top+9])[1]
            center = left+int(np.median(cols))
            if abs(center-x)>U or center<14 or center+14>self.width:
                break
            x = center
            patch = np.s_[U+top:U+top+U+2,x-14:x+14]
            features = describe(self.images[i][patch],self.masks[i][patch].astype(bool))
            centers.append((i,x,top,features))
        return centers

    def events(self,model,stop=None):
        stop = stop or Event()
        line = np.uint8(self.lines)
        line = cv.morphologyEx(line,cv.MORPH_OPEN,np.ones((2,4),np.uint8),anchor=(1,0))
        line = cv.morphologyEx(line,cv.MORPH_CLOSE,np.ones((3,5),np.uint8))
        _,blob,stats,_ = cv.connectedComponentsWithStats(line)
        decisions = []
        for k,(left,first,width,n,area) in enumerate(stats[1:],1):
            if stop.is_set():
                raise InterruptedError()
            first,last = int(first),int(first+n-1)
            if n<2 or n>RATE*6 or area<12 or width>U*6:
                continue
            def center(j):
                return int(np.median(np.flatnonzero(blob[j]==k)))
            a,b = center(first),center(last)
            outgoing = self.depart(last,b,1)
            if len(outgoing)<2 or max(r[2] for r in outgoing)<.45*U:
                continue
            incoming = self.depart(first,a,-1)
            reversing = len(incoming)>=2 and max(r[2] for r in incoming)>=.45*U
            def score(path):
                vectors = [p[-1] for p in path if p[2]>.15*U][:6]
                return np.median(probability(vectors,model)) if vectors else .5
            before,after = score(incoming),score(outgoing)
            info = labels(before,after,float(model["cutoff"]))
            decisions.append(dict(x=b/(self.width-1),begin=self.times[first],end=self.times[last],
                                  seconds=self.times[(first+last)//2],reversal=bool(reversing),
                                  pre=len(incoming),post=len(outgoing),confirmed_at=self.times[outgoing[-1][0]],
                                  joint=bool(reversing and info["temporal"]),**info))
        return decisions
