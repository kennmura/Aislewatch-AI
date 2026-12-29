"""Streaming anonymous association. Only numeric regions and time enter the matching step."""
from collections import defaultdict
import math
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from gr28.tracks import blobs,overlap,matrix,summarize
from gr28.edges import regions
from gr28.learn import infer
from region32.detect import extractor,candidates

def scale(box,w,h):
    return (max(0,math.floor(box[0]*320/w)),max(0,math.floor(box[1]*200/h)),
            min(320,math.ceil(box[2]*320/w)),min(200,math.ceil(box[3]*200/h)))

def anonymous(auto, supplied):
    # Avoid exposing insertion order, region family or human/automatic origin.
    return sorted(set(tuple(b) for b in supplied) |
      {tuple(b) for b in auto if all(overlap(b,q)<.60 for q in supplied)})

def features(lab,b):
    l,t,r,d=b
    return ((l+r)/2,(t+d)/2,r-l,d-t,*cv.mean(lab[t:d,l:r])[:3],1.,b)

def detect(engine,frame):
    im=cv.resize(frame,(320,200),interpolation=cv.INTER_AREA)
    boxes=[z[8] for z in blobs(im)+regions(im)+candidates(engine,im)]
    return cv.cvtColor(cv.GaussianBlur(im,(3,3),0),cv.COLOR_BGR2Lab),boxes

class Tracker:
    def __init__(self,model):
        self.model=model
        self.active={}
        self.next=0
        self.approved=set()
    def close(self,i):
        tr=self.active.pop(i)
        a=tr[0][0]
        track=summarize([(t-a,b) for t,b in tr],tr[-1][0]-a+1)
        if track and infer(self.model,track)>=.5:self.approved.add(i)
    def step(self,t,dets):
        for i in list(self.active):
            if t-self.active[i][-1][0]>4:self.close(i)
        used={}
        if self.active and dets:
            cost=matrix(list(self.active.values()),dets,t)
            keys=list(self.active)
            rows,cols=linear_sum_assignment(np.c_[np.where(cost<3,cost,1e5),np.full((len(keys),len(keys)),3.)])
            used={int(j):keys[i] for i,j in zip(rows,cols) if j<len(dets)}
        out={}
        for j,d in enumerate(dets):
            if j in used:i=used[j]
            else:
                i=self.next
                self.next+=1
                self.active[i]=[]
            self.active[i].append((t,d))
            out[i]=d[8]
        return out
    def finish(self):
        for i in list(self.active):self.close(i)

def plans(events):
    inputs={arm:defaultdict(list) for arm in 'ABC'}
    for frames in events.values():
        for t,(b,start,vis) in frames.items():
            if b is not None:
                inputs['C'][t].append(b)
                if start:inputs['B'][t].append(b)
    return inputs

def measure(events,outputs,approved):
    answer={}
    for mode,accepted in [('paths',None),('scored',approved)]:
        hits={}
        for key,frames in events.items():
            hits[key]={t:{i for i,z in outputs[t].items() if (accepted is None or i in accepted) and overlap(z,b)>=.30}
                       for t,(b,_,_) in sorted(frames.items()) if b is not None}
        ids=sorted({i for rows in hits.values() for h in rows.values() for i in h})
        count={k:defaultdict(int) for k in events}
        for k,rows in hits.items():
            for hs in rows.values():
                for i in hs:count[k][i]+=1
        keys=sorted(events)
        # Maximize complete matches first. Never give credit twice for the same ID.
        benefit=np.zeros((len(keys),len(ids)+len(keys)),dtype=np.int64)
        boost=1+sum(map(len,hits.values()))
        for j,k in enumerate(keys):
            for m,i in enumerate(ids):
                c=count[k].get(i,0)
                if c:benefit[j,m]=c+boost*int(c==len(hits[k]))
        a,b=linear_sum_assignment(-benefit)
        data={}
        for row,col in zip(a,b):
            k=keys[row]; f=events[k]; h=hits[k]
            i=ids[col] if benefit[row,col] else None
            missing=[t for t in h if not h[t]]
            breaks=[t for t in h if i not in h[t]]
            hidden=[t for t,v in f.items() if v[0] is None]
            if not h:raise ValueError('no visible product')
            pickup=next(t for t,v in f.items() if v[1])
            data[k]=dict(n=len(h),source=bool(h.get(pickup)),later_missing=sum(t>pickup for t in missing),
                  covered=len(h)-len(missing),best=len(h)-len(breaks),first_break=next(iter(breaks),None),
                  first_miss=next(iter(missing),None),misses=missing,unknown=hidden,
                  partial_misses=sum(f[t][2]=='partial' for t in missing),
                  partial=sum(v[2]=='partial' for v in f.values()),
                  complete_visible=not breaks,continuous=not breaks and not hidden,
                  endpoints=i in h.get(pickup,set()) and i in h.get(max(f),set()),
                  association_loss=len(breaks)-len(missing),matched=i)
        answer[mode]=data
    return answer

def evaluate(frames,events,model,detector=detect):
    inputs=plans(events)
    trackers={a:Tracker(model) for a in inputs}
    observations={a:{} for a in inputs}
    wanted={t for f in events.values() for t in f}
    engine=extractor()
    for t,frame in enumerate(frames):
        lab,automatic=detector(engine,frame)
        cache={}
        for a,tr in trackers.items():
            boxes=anonymous(automatic,inputs[a].get(t,()))
            for box in boxes:
                if box not in cache:cache[box]=features(lab,box)
            out=tr.step(t,[cache[b] for b in boxes])
            if t in wanted:observations[a][t]=out
        if (t+1)%1000==0:print('decoded',t+1,flush=True)
    data={}
    for a,tr in trackers.items():
        tr.finish()
        if set(observations[a])!=wanted:raise ValueError('missing frames')
        data[a]=dict(measure(events,observations[a],tr.approved),ntracks=tr.next,above=len(tr.approved),
                     supplied=sum(map(len,inputs[a].values())))
    return data
