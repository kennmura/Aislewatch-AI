"""Local replay. Distinguishes automatic proposals from initialized tracking."""
from collections import deque,Counter
import math
from pathlib import Path
from threading import Event
import time
import numpy as np
import cv2 as cv
from .follow import Follow,crop,dist,pixel,xyxy,iou
from .front import Front
from .motion import proposals,stable_boxes
from .pairs import desc,pair,predict
from .placement16 import Placement,Zone
from edge.pilot import frames
from edge.pilot_equipment import Equipment

class Route:
    def __init__(self,item,zones,t,im,b,src,strength,manual=False,neural=False):
        self.key=item
        self.p=Placement(item,zones,src)
        self.f=Follow(im,b,transformer=neural or manual)
        self.start=t
        self.manual=manual
        self.p.update(t,item,xyxy(b,im),1.)
        self.path=[[t,*xyxy(b,im),1.]]
        self.score=strength
        self.excursion=0
        self.sep=0
        self.pickup=None
        self.events=[]
        self.active=True
        self.held=False
        self.released=False
        self.last_motion=t
        self.first_desc=desc(crop(im,b))
        self.n=0
    def sample(self,t,im,moving=None):
        a=self.f.step(im)
        return a
    def update(self,t,im,estimate,moving=None,conflict=False):
        self.n+=1
        if not estimate or conflict:
            self.path.append([t,None,None,None,None,0.])
            self.p.update(t,self.key,None,0.,observed=False,conflict=conflict,zones=moving)
            self.sep=0
            if conflict or t-self.start>35 or self.f.missed>=3:self.active=False
            return
        b,confidence,speed,edge,relink=estimate
        s=math.sqrt(b[2]*b[3])
        geom=xyxy(b,im)
        self.path.append([t,*geom,round(confidence,5)])
        distance=dist(b,self.f.seed)/s
        self.excursion=max(self.excursion,distance)
        self.sep=self.sep+1 if distance>=.65 else 0
        if speed>.15:
            self.held=True
            self.last_motion=t
            self.released=False
        if self.sep>=2 and self.pickup is None:
            consistent=float(predict([pair(self.first_desc,desc(crop(im,b)))])[0])
            # Single-frame hops and a pure appearance score are insufficient.
            if (consistent>=.46 and self.score>=.62 and confidence>=.52
                and t-self.start>=.14 and self.held):
                self.pickup=dict(kind='pickup',item_id=self.key,seconds=self.path[-self.sep][0],
                    confirmed_at=t,source=self.p.source,initial_score=round(self.score,5),
                    match_score=round(consistent,5),verified=False,alert=False)
        # A transfer requires measured local withdrawal next to the settled product.
        # A motionless covered hand is never treated as separating.
        hand=None
        if self.held and not self.released:
            hand=True
            if speed<.115 and edge>.16 and t-self.last_motion<=1.65 and not relink:
                link=float(predict([pair(self.first_desc,desc(crop(im,b)))])[0])
                if link>=.53 and self.excursion>=.7:
                    self.released=True
                    hand=False
        self.events.extend(self.p.update(t,self.key,geom,confidence,hand=hand,
                                          relink=relink,zones=moving))
        if self.p.result()['kind']=='shelf' or t-self.start>=35:self.active=False
        if not self.manual and not self.pickup and (t-self.start>1.1 or (self.n>=3 and self.excursion<.21)):
            self.active=False
    def output(self):
        return dict(item_id=self.key,assisted=self.manual,pickup=self.pickup,
                    placement=self.p.result(),events=self.events,points=self.path)

class Engine:
    def __init__(self,zones,*,seed=None,neural=False,rim=None,overhead=False):
        if not 1<=len(zones)<=16 or len({a.id for a in zones})!=len(zones):raise ValueError('Specify unique calibrated zone IDs')
        self.zones=list(zones)
        self.seed=seed
        self.manual=seed is not None
        self.neural=neural
        self.rim=rim
        self.overhead=overhead and seed is None
        self.front=None
        self.tracker=None
        self.active=[]
        self.closed=[]
        self.history=deque(maxlen=8)
        self.next_id=0
        self.recent={}
        self.durations=[]
        self.last=-1.
        self.stats=Counter()
        self.shelves=None
        if not any(z.kind=='shelf' for z in zones):raise ValueError('Need a shelf')
        if rim:
            mobile=[z for z in zones if z.kind!='shelf']
            if len(mobile)!=1 or mobile[0].id!=rim['id']:raise ValueError('Specify exactly one approved mobile receptacle')
            self.target=mobile[0]
    def add(self,t,im,b,key,score):
        self.next_id+=1
        if self.next_id>2000:raise ValueError('Too many proposals, split recording')
        self.active.append(Route('product-'+str(self.next_id),self.zones,t,im,b,key,score,self.manual,self.neural or self.overhead))
    def step(self,t,im):
        began=time.perf_counter()
        if not math.isfinite(t) or t<0 or t<=self.last:raise ValueError('Invalid sample clock')
        if self.last>=0 and t-self.last>.65:raise ValueError('Frame gap, split into separate clips')
        if self.history:
            pt,prev=self.history[-1]
            if im.shape!=prev.shape:raise ValueError('Camera geometry changed')
            if (cv.absdiff(prev[::4,::4],im[::4,::4]).mean(axis=2)>50).mean()>.52:
                raise ValueError('Scene cut. Split the source and recalibrate.')
        self.last=t
        h,w=im.shape[:2]
        current=None
        if self.shelves is None:
            self.shelves={z.id:pixel(z.box,im) for z in self.zones if z.kind=='shelf'}
            if self.rim:self.tracker=Equipment(self.target.kind,pixel(self.rim['box'],im))
            self.stock=im
            self.outlines=stable_boxes(im,self.shelves,min(h,w))
            self.refreshed=t
            if self.overhead:self.front=Front(im,self.shelves)
        if self.tracker:
            update=self.tracker.step(im)
            current=[] if not update else [Zone(self.target.id,self.target.kind,xyxy(update[0],im))]
        if self.front is not None:
            # Paired front and shelf evidence. Never infer a pickup from a reach alone.
            seed=self.front.step(t,im)
            if seed:
                u,orig,b,key,score,emerged,depth=seed
                self.stats['front_pairs']+=1
                if len(self.active)<6 and not any(dist(b,z.f.b)<b[2] for z in self.active):
                    self.add(u,orig,b,key,score)
                    route=self.active[-1]
                    route.f.base=self.stock
                    route.f.v=(emerged[0]-b[0],emerged[1]-b[1])
        if not self.manual and len(self.history)>=3 and t-self.history[0][0]>=.24:
            _,base=self.history[0]
            if t-self.refreshed>1.5:
                self.outlines=stable_boxes(base,self.shelves,min(h,w))
                self.refreshed=t
            seeds=proposals(base,prev,im,self.shelves,self.outlines)
            self.stats['candidate_pairs']+=len(seeds)
            for score,key,b,q,peak,learned in seeds:
                if len(self.active)>=6:break
                if score<.72:continue
                if self.front and (score<.82 or peak<.78):continue
                if not self.front and min(b[2:])<.041*min(h,w):continue
                # Reject a hand that paused on merchandise then retracted.
                at_rest=crop(self.stock,b)
                if cv.cvtColor(at_rest,cv.COLOR_BGR2GRAY).std()<8:continue
                # A large foreground object enclosing a candidate is often a passing shopper.
                x,y,a,d=b
                region=(slice(max(0,y-d),y+d*2),slice(max(0,x-a),x+a*2))
                if (cv.absdiff(self.stock[region],im[region]).max(2)>32).mean()>.68:continue
                if np.mean(cv.absdiff(at_rest,crop(prev,b)).max(2)>34)>.46:continue
                if cv.matchTemplate(crop(prev,b),at_rest,cv.TM_CCOEFF_NORMED)[0,0]<.50:continue
                if any(dist(b,z.f.b)<max(b[2],z.f.b[2]) or dist(q,z.f.b)<b[2] for z in self.active):continue
                if any(t-time0<.9 and dist(b,box)<1.4*max(box[2],b[2]) for time0,box in self.recent.values()):continue
                self.add(pt,prev,b,key,score)
                self.active[-1].f.base=base
        if self.manual and self.next_id==0 and t+1e-6>=self.seed['seconds']:
            self.add(t,im,pixel(self.seed['box'],im),self.seed.get('source'),1.)
        moves=[z.sample(t,im) if z.start<t else None for z in self.active]
        disputed=set()
        for i,a in enumerate(moves):
            if a is not None:
                for j,b in enumerate(moves[:i]):
                    if b is not None and iou(a[0],b[0])>.48:disputed.update((i,j))
        for i,z in enumerate(self.active):
            if t<=z.start:continue
            z.update(t,im,moves[i],current,conflict=i in disputed)
            if z.pickup:self.recent[z.key]=(t,z.f.seed)
            if not z.active and (z.pickup or z.manual):self.closed.append(z.output())
        self.recent={k:v for k,v in self.recent.items() if t-v[0]<.9}
        self.active=[z for z in self.active if z.active]
        self.history.append((t,im))
        self.stats['samples']+=1
        self.durations.append((time.perf_counter()-began)*1000)
    def result(self):
        if len(self.history)<2 or (self.manual and not self.next_id):raise ValueError('Insufficient samples or seed outside recording')
        tracks=self.closed+[z.output() for z in self.active if z.pickup or z.manual]
        return dict(version='0.16',mode='assisted' if self.manual else 'automatic',
               tracks=tracks,started=self.next_id,stats=dict(self.stats),p95_ms=round(float(np.percentile(self.durations,95)),2),
               alerts_enabled=False,commercial_release=False)
def replay(path,zones,*,start=0.,end=None,seed=None,rim=None,neural=False,rate=10,overhead=False,stop=None):
    if not 2<=rate<=30 or start<0 or (end is not None and end<=start):raise ValueError('Invalid interval/rate')
    stop=stop or Event()
    detector=Engine(zones,seed=seed,neural=neural,rim=rim,overhead=overhead)
    for t,frame,_ in frames(Path(path),stop,rate,1800):
        if t<start:continue
        if end is not None and t>=end:break
        if max(frame.shape[:2])>960:
            scale=960/max(frame.shape[:2])
            frame=cv.resize(frame,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        detector.step(t,frame)
    if stop.is_set():raise InterruptedError('Replay cancelled')
    return detector.result()
