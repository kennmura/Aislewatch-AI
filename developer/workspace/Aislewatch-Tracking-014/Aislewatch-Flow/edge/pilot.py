"""Experimental, local import-only product tracker. No pose, identity or notification dependency."""
from pathlib import Path
from threading import Event
from collections import deque,Counter
import time,math,os
import numpy as np
import cv2
from . import vision,reacquire
from .pilot_features import weights,descriptor,infer,KINDS
from .pilot_state import Observation,Episode

def crop(im,b):
    x,y,w,h=b
    return im[y:y+h,x:x+w]

def bounds(r,w,h):
    if not isinstance(r,(tuple,list)) or len(r)!=4 or any(type(i) not in (float,int) or not 0<=i<=1 for i in r):
        raise ValueError('Use normalized rectangles on a letterboxed preview')
    x,y,a,b=r
    if x+a>1.000001 or y+b>1.000001 or a<.025 or b<.025:raise ValueError("Invalid zone")
    return tuple(round(v*d) for v,d in zip(r,(w,h,w,h)))

def pad(b,g,w,h):
    x,y,a,d=b
    l=max(0,x-g);top=max(0,y-g)
    return (l,top,min(w,x+a+g)-l,min(h,y+d+g)-top)

def overlap(a,b):
    x,y,w,h=a
    X,Y,W,H=b
    return max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))

def inside(b,r,f=.76):
    return bool(r and overlap(b,r)>=f*b[2]*b[3])

def norm(b,w,h):
    return [round(float(v)/d,7) for v,d in zip(b,(w,h,w,h))]

def match(im,template,box,radius):
    h,w=im.shape[:2]
    u,v,dx,dy=pad(box,radius,w,h)
    tw,th=template.shape[1],template.shape[0]
    if dx<tw or dy<th:return None,[]
    scores=cv2.matchTemplate(im[v:v+dy,u:u+dx],template,cv2.TM_CCOEFF_NORMED)
    _,peak,_,(x,y)=cv2.minMaxLoc(scores)
    scores[max(0,y-th//2):y+th//2+1,max(0,x-tw//2):x+tw//2+1]=-1
    return (x+u,y+v,tw,th),[peak,float(scores.max())]

def frames(path,stop,rate,max_seconds):
    # Force FFmpeg file demux only. No URL/playlist protocols or audio.
    from .track_clips import _local
    p=_local(path)
    if not p.is_file():raise ValueError("Local recording required")
    with p.open("rb") as file:
        header=file.read(12)
    if not (header[4:8] in (b'ftyp',b'moov',b'wide',b'free') or
            (header[:4]==b'RIFF' and header[8:]==b'AVI ') or header[:4]==bytes.fromhex("1a45dfa3")):
        raise vision.VisionError('Use a supported local video container, not a playlist.')
    cap=cv2.VideoCapture(str(p.resolve()),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2,cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,5000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,5000])
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);count=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width=cap.get(3);height=cap.get(4)
        if not cap.isOpened() or not (1<=fps<=240 and 128<=width<=4096 and 96<=height<=4096 and width*height<=8847360):
            raise vision.VisionError('Unreadable video or unsupported dimensions. Use a fixed camera and original local video.')
        if count<=0 or count/fps>max_seconds+.1:raise vision.VisionError("Unsupported recording length")
        i=0;last=-1;target=0
        while not stop.is_set() and cap.grab():
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t<=last or t>max_seconds+.1:
                raise vision.VisionError('Timestamp discontinuity. Split at the discontinuity and recalibrate.')
            i+=1
            last=t
            if t+1e-6<target:continue
            ok,im=cap.retrieve()
            if not ok:raise vision.VisionError('Frame decode failed')
            target=max(target+1/min(rate,fps),t)
            yield t,im,1/fps
        if not stop.is_set() and (i<2 or abs(count-i)>1):
            raise vision.VisionError("Incomplete file. No quiet decision permitted.")
    finally:cap.release()

class Engine:
    def __init__(self,shelves,basket=None,boundary=None,*,on_event=None,rate=12,width=640,learned=False,aggregate=True,approved=None,minimum=None):
        if width not in (320,640,960) or not 1<=rate<=15:raise ValueError("Unsupported resolution or sampling rate")
        self.w=width;self.h=width*9//16
        if not 1<=len(shelves)<=5 or any(not isinstance(k,str) or not k.strip() or k in ('cart','basket') for k in shelves):
            raise ValueError("Name one to five monitored shelves")
        self.shelves={k:bounds(v,self.w,self.h) for k,v in shelves.items()}
        self.basket=bounds(basket,self.w,self.h) if basket else None
        self.boundary=bounds(boundary,self.w,self.h) if boundary else None
        zones=[r for r in [*self.shelves.values(),self.basket,self.boundary] if r]
        if any(overlap(a,b) for i,a in enumerate(zones) for b in zones[:i]):raise ValueError("Overlapping calibrated areas")
        self.rate=rate;self.cb=on_event;self.learned=learned;self.aggregate=aggregate
        self.active=[];self.events=[];self.log=[];self.seq=0;self.count=Counter()
        self.prev=deque(maxlen=8);self.ledger=[];self.last=-1.;self.next_seed=0
        self.net=weights();self.threshold=.35 if minimum is None else float(minimum)
        self.mover=None
        if approved:
            from .pilot_equipment import Equipment
            if basket or set(approved)!={'kind','box'}:raise ValueError('Mark one designated container')
            self.mover=Equipment(approved['kind'],bounds(approved['box'],self.w,self.h))
        self.equipment=approved
        self.durations=deque(maxlen=10000)
        self.containers=[]
        self.interrupted=False
        self.original=None

    def emit(self,events):
        for e in events:
            if len(self.events)>=2000:raise vision.VisionError('Replay event budget reached. Split the recording.')
            self.events.append(e)
            if self.cb:self.cb(e)

    def original_box(self,r):
        x,y,w,h=r
        dx,dy,a,b=self.original
        left=max(x,dx);top=max(y,dy)
        right=min(dx+a,x+w);bottom=min(dy+b,y+h)
        if right<=left or bottom<=top:return None
        return [round(v,7) for v in ((left-dx)/a,(top-dy)/b,(right-left)/a,(bottom-top)/b)]

    def retire(self,tr):
        if tr['state'].state=='candidate':return
        if tr.get('last') is not None:
            self.emit(tr['state'].end(tr['last'].__class__(**{**vars(tr['last']),'time':self.last})))
        self.ledger.append(dict(track_id=tr['state'].key,source_zone=tr['state'].source,
                                points=list(tr['points']),gaps=tr['gaps'],conflict=tr['state'].conflict))

    def probability(self,features):
        key=str(self.net['selected'])
        x=np.array(features)
        return infer(self.net[key],x[:,:13] if key=='simple' else x)

    def candidates(self,t,im,delta,old):
        # Harvest a bounded set of moving high-resolution shelf patches. Persistent
        # difference, a door, or a foreground component alone can never emit.
        s=self.w/640
        mask=cv2.morphologyEx((delta>24).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        props=[]
        for name,r in self.shelves.items():
            x,y,w,h=r
            contours,_=cv2.findContours(crop(mask,r),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(contours,key=cv2.contourArea,reverse=True)[:5]:
                u,v,a,b=cv2.boundingRect(c)
                if min(a,b)<4*s or a*b<60*s*s:continue
                if a*b>.35*w*h:self.count['large_change']+=1
                p=(x+u,y+v,a,b)
                if min(a,b)>=8*s and max(a,b)<=83*s:
                    props.append((name,p))
                if max(a,b)>24*s:
                    size=round(min(39*s,max(16*s,min(a,b)*.7)))
                    for X,Y in [(x+u,y+v),(x+u+a-size,y+v+b-size),(x+u+(a-size)//2,y+v+(b-size)//2)]:
                        q=(X,Y,size,size)
                        if X>=0 and Y>=0 and X+size<=self.w and Y+size<=self.h and inside(q,r):
                            props.append((name,q))
        # Second proposal family: a closed outline in a stable pre-motion image.
        # This avoids template boxes spanning both the vacated shelf and the hand.
        outlines=[]
        initial=self.prev[-3][1]
        for name,r in self.shelves.items():
            zone=crop(initial,r)
            if not (crop(mask,r).any()):continue
            edges=cv2.Canny(zone,38,90)
            edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                u,v,a,b=cv2.boundingRect(c)
                if min(a,b)<max(7,10*s) or max(a,b)>74*s or max(a,b)>min(a,b)*2.7:continue
                q=(u+r[0],v+r[1],a,b)
                occ=cv2.contourArea(c)/(a*b)
                if occ<.38 or crop(mask,q).mean()<.19:continue
                if cv2.absdiff(crop(initial,q),crop(self.prev[-2][1],q)).mean()>14:continue
                outlines.append((occ*a*b,name,q))
        outlines=sorted(outlines,reverse=True)[:14]
        self.count['outline_candidates']+=len(outlines)
        todo=[];ft=[]
        for _,name,q in outlines:
            patch=crop(initial,q)
            if np.std(patch)<9:continue
            ft.append(descriptor(patch))
            todo.append((name,q,patch))
        for name,b in props[:36]:
            if any(inside(b,p['box'],.3) or inside(p['box'],b,.3) for p in self.active):continue
            patch=crop(old,b)
            if min(patch.shape[:2])<6 or np.std(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY))<10:continue
            # Reject regions already moving before the departure.
            if len(self.prev)>=3 and cv2.absdiff(crop(self.prev[-3][1],b),patch).mean()>19:continue
            ft.append(descriptor(patch))
            todo.append((name,b,patch))
        self.count['patches']+=len(todo)
        if not todo:return
        probs=self.probability(ft)
        for i in np.argsort(-probs[:,1]):
            name,b,patch=todo[i]
            p=probs[i]
            best=KINDS[int(p.argmax())]
            self.count[best]+=1
            if len(self.log)<3000:self.log.append([round(t,4),name,norm(b,self.w,self.h),best,round(float(p[1]),4)])
            if best=='door':self.count["door_search_only"]+=1
            if p[1]<self.threshold or int(p.argmax())!=1 or len(self.active)>=18:continue
            if any(inside(b,a['box'],.3) or inside(a['box'],b,.3) for a in self.active):continue
            # A reaching hand can look like a package. Require inventory at
            # this exact position before the reach, with no reverse interpolation.
            prior=next((a for t0,a in reversed(self.prev) if t-t0>=.4),None)
            if prior is None or cv2.absdiff(crop(prior,b),patch).mean()>25:
                self.count['no_prior_stock']+=1
                continue
            dest,scores=match(im,patch,b,round(44*s))
            if not scores or not reacquire.pilot_unique(scores,0,minimum=.65,margin=.045):continue
            dist=math.dist(b[:2],dest[:2])
            if dist<max(2,.12*min(b[2:])):continue
            if cv2.absdiff(patch,crop(im,b)).mean()<14:continue
            self.seq+=1
            pt=self.original_box(b)
            origin_t=next((t0 for t0,a in reversed(self.prev) if np.shares_memory(a,patch)),self.prev[-1][0])
            self.active.append(dict(state=Episode('p'+str(self.seq),name,self.shelves,learned=self.learned),
                    start=t,box=b,anchor=b,patch=patch.copy(),previous=t,prior=float(p[1]),points=deque([[origin_t,*pt]] if pt else [],maxlen=600),
                    gaps=[],lost=False,conf=float(p[1]),last=None))
            self.count["seeded"]+=1

    def step(self,t,frame,*,containers=()):
        started=time.perf_counter()
        if not math.isfinite(t) or t<=self.last:raise vision.VisionError("Backwards source clock")
        self.last=t
        h,w=frame.shape[:2];s=min(self.w/w,self.h/h)
        a,b=round(w*s),round(h*s);x,y=(self.w-a)//2,(self.h-b)//2
        if self.original and self.original!=(x,y,a,b):raise vision.VisionError('Camera resolution changed')
        self.original=x,y,a,b
        im=np.zeros((self.h,self.w,3),np.uint8)
        im[y:y+b,x:x+a]=cv2.resize(frame,(a,b),interpolation=cv2.INTER_AREA)
        moving=self.mover.step(im) if self.mover else None
        if not self.prev:self.prev.append((t,im));return
        before,old=self.prev[-1]
        delta=cv2.cvtColor(cv2.absdiff(im,old),cv2.COLOR_BGR2GRAY)
        if t-before>max(.5,2/self.rate) or (delta[y:y+b,x:x+a]>45).mean()>.48:
            self.interrupted=True;self.count['discontinuity']+=1
            for tr in self.active:self.retire(tr)
            self.active=[];self.prev.clear()
        if self.interrupted:raise vision.VisionError("Camera cut or time gap. Split the recording.")
        if len(self.prev)>=3 and t>=self.next_seed:
            self.candidates(t,im,delta,old)
            self.next_seed=t+.065
        survivors=[]
        observations=[]
        for tr in self.active:
            state=tr['state']
            box=tr['box'];template=tr['patch']
            gap=t-tr['previous'] if tr['lost'] else 0
            new,peaks=match(im,template,box,round((50 if not gap else 65)*self.w/640))
            valid=reacquire.pilot_unique(peaks,gap,minimum=.68 if gap else .60,margin=.10 if gap else .035)
            if not valid or any(inside(new,p[1],.55) for p in observations):
                if peaks and peaks[0]>.64 and len(peaks)>1 and peaks[0]-peaks[1]<.035:state.conflict=True
                if not tr['lost']:tr['gaps'].append(round(t,5))
                tr['lost']=True
                if t-tr['previous']>.35 or state.conflict:self.retire(tr)
                else:survivors.append(tr)
                continue
            surroundings=pad(new,round(13*self.w/640),self.w,self.h)
            observations.append((tr,new,peaks[0],surroundings))
        if observations:
            ft=[descriptor(crop(im,o[1])) for o in observations]+[descriptor(crop(im,o[3])) for o in observations]
            probs=self.probability(ft)
        for i,(tr,new,score,outer) in enumerate(observations):
            state=tr['state'];zone=next((k for k,r in self.shelves.items() if inside(new,r)),None)
            stock=tr['anchor'];prev=tr['box']
            size=max(6,min(stock[2:]))
            speed=math.dist(prev[:2],new[:2])/size
            offset=math.dist(stock[:2],new[:2])/size
            source_change=cv2.absdiff(tr['patch'],crop(im,stock)).mean()
            ring=max(1,outer[2]*outer[3]-new[2]*new[3])
            motion=((crop(delta,outer)>21).sum()-(crop(delta,new)>21).sum())/ring
            hp=float(probs[i+len(observations),2])
            # Check a contact-sized patch independently of the product itself.
            px,py,pw,ph=new
            g=max(8,round(min(24,max(pw,ph)*.65)))
            near=[(px+pw,py+ph//3,g,g),(px-g,py+ph//3,g,g),(px,py-g,g,g),(px,py+ph,g,g)]
            hand_crops=[descriptor(crop(im,b)) for b in near if b[0]>=0 and b[1]>=0 and b[0]+g<=self.w and b[1]+g<=self.h and (crop(delta,b)>21).mean()>.10]
            hand=bool(hand_crops and self.probability(hand_crops)[:,2].max()>.22 and motion>.03)
            tr['conf']=.65*tr['conf']+.35*float(probs[i,1]) if self.aggregate else float(probs[i,1])
            active_boxes=[(kind,r,rel) for kind,r,rel in containers if kind in ('basket','cart') and inside(new,r,.95)]
            if inside(new,self.basket,.95):active_boxes.append(('basket',self.basket,speed))
            if moving and inside(new,moving[0],.95):
                dx,dy=moving[1]
                relative=math.hypot(new[0]-prev[0]-dx,new[1]-prev[1]-dy)/size
                active_boxes.append((self.mover.kind,moving[0],relative))
            receptacle=active_boxes[0][0] if len(active_boxes)==1 else None
            steady=active_boxes[0][2]<.075 if receptacle else speed<.075
            obs=Observation(t,norm(new,self.w,self.h),offset,speed,bool(hand),zone=zone,container=receptacle,
                inside=bool(receptacle),stable=bool(steady),prior_stock=bool(source_change>20 and tr['conf']>=self.threshold),
                boundary=inside(new,self.boundary),confidence=float(score*tr['conf']),equipment_ok=bool(receptacle),
                conflict=len(active_boxes)>1,gap=tr['lost'])
            pt=self.original_box(new)
            if pt:tr['points'].append([round(t,6),*pt])
            tr.update(last=obs,box=new,previous=t,lost=False)
            self.emit(state.update(obs))
            expired=(state.state=='candidate' and t-tr['start']>1.4) or state.state=='shelf' or t-tr['start']>35
            if expired:self.retire(tr)
            else:survivors.append(tr)
        self.active=survivors
        self.prev.append((t,im))
        self.count['samples']+=1
        self.durations.append((time.perf_counter()-started)*1000)

    def finish(self,duration):
        for tr in self.active:self.retire(tr)
        self.active=[]
        if self.interrupted:raise vision.VisionError("Camera cut or time gap. Split at each break and check the zones.")
        return dict(events=self.events,tracks=self.ledger,duration_s=duration,candidates=self.log,
                    counts=dict(self.count),pose=False,verified=False,notifications=False,
                    p95_processing_ms=float(np.percentile(self.durations,95)) if self.durations else None)

def analyze(path,shelves,basket=None,*,stop=None,on_event=None,boundary=None,max_seconds=1800,
            rate=12,width=640,learned=False,aggregate=True,start_s=0,end_s=None,minimum=None,approved=None):
    engine=Engine(shelves,basket,boundary,on_event=on_event,rate=rate,width=width,learned=learned,aggregate=aggregate,minimum=minimum,approved=approved)
    stop=stop or Event()
    duration=0
    from contextlib import closing
    with closing(frames(path,stop,rate,max_seconds)) as stream:
        for t,image,interval in stream:
            if t<start_s:continue
            if end_s is not None and t>=end_s:break
            engine.step(t,image)
            duration=t+interval
    if stop.is_set():raise vision.VisionError('Cancelled')
    if not engine.prev or duration<=start_s:raise vision.VisionError('No decodable interval')
    return engine.finish(duration)
