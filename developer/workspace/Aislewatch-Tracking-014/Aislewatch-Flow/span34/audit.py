"""Observe the actual closed tracks. Do not change the production of associations or scores."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import contextlib
import sys
import time
import cv2 as cv
from arms34 import study as S, track as T
from readout34 import audit as R
from gr28.learn import sha, save, read

D=S.U/'span34'
OUT=D/'lifecycle.json'
need=S.need
BASE=T.Tracker


def stamp():
    need(sha(R.OUT)=='eb2e5a57f9e0903d5bc147310e1ba6bf9ce9e0316395c7c8843dde9460b3a878')
    return dict(parent=R.stamp(),sanity=sha(R.OUT),script=sha(Path(__file__)),plan=sha(D/'PLAN.md'))


def decode(path,n):
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    try:
        need(cap.isOpened() and cap.get(5)==30 and cap.get(7)==n)
        for t in range(n):
            ok,frame=cap.read()
            need(ok and frame.shape==(680,920,3) and cap.get(1)==t+1)
            yield frame
        need(not cap.read()[0])
    finally:
        cap.release()


def recorder(events,ceilings,instances):
    monitored={t:(k,b) for k,f in events.items() for t,(b,_,_) in f.items()}
    need(len(monitored)==sum(map(len,events.values())))

    class Capture(BASE):
        def __init__(self,model):
            super().__init__(model)
            self.hits={}
            self.details={k:{} for k in events}
            self.ended=0
            instances.append(self)

        def step(self,t,dets):
            out=super().step(t,dets)
            if t in monitored:
                key,b=monitored[t]
                for i,z in out.items():
                    if T.overlap(z,b)>=.30:
                        self.hits.setdefault(i,{}).setdefault(key,[]).append(t)
            return out

        def close(self,i):
            path=self.active[i]
            super().close(i)
            self.ended+=1
            if i not in self.hits:
                return
            v=R.inspect(self.model,ceilings,path)
            need((v['stage']=='approved')==(i in self.approved))
            for key,h in self.hits.pop(i).items():
                pts=events[key]
                first,last=min(pts),max(pts)
                left=sum(t<first for t,b in path)
                right=sum(t>last for t,b in path)
                middle=[(t,b) for t,b in path if first<=t<=last]
                need([t for t,b in middle if T.overlap(b[8],pts[t][0])>=.30]==h)
                exact=sum(tuple(b[8])==tuple(pts[t][0]) for t,b in middle)
                in_window=R.inspect(self.model,ceilings,middle)
                self.details[key][str(i)]=dict(first=path[0][0],last=path[-1][0],
                    before=left,after=right,inside=len(middle),exact=exact,hits=h,
                    full=v,marked_only=in_window)
    return Capture


def pack(details,actual):
    out={}
    for k,paths in details.items():
        p=actual['paths'][k]
        q=actual['scored'][k]
        matched=None if p['matched'] is None else str(p['matched'])
        need((len(paths[matched]['hits']) if matched else 0)==p['best'])
        by={}
        for i,v in paths.items():
            need(v['before']+v['inside']+v['after']==v['full']['points'])
            need(v['last']-v['first']+1==v['full']['span'])
            for t in v['hits']:
                by[t]=max(by.get(t,0),R.STAGES.index(v['full']['stage']))
        counts=Counter(R.STAGES[i] for i in by.values())
        need(len(by)==p['covered'] and counts['approved']==q['covered'])
        counts['uncovered']=p['n']-len(by)
        out[k]=dict(matched=matched,stages=dict(counts),tracks=paths)
    return out


def execute():
    start=time.perf_counter()
    cv.setNumThreads(1)
    need(cv.getNumThreads()==1 and T.Tracker is BASE)
    stamps=stamp()
    baseline=read(R.HISTORY)
    S.verify(baseline)
    model=S.model()
    ceilings=R.forest(model)
    rows={}
    for key in ('merl1','merl10'):
        tic=time.perf_counter()
        file,n,events=S.source(key)
        instances=[]
        with patch.object(T,'Tracker',recorder(events,ceilings,instances)):
            replay=T.evaluate(decode(file,n),events,model)
        need(T.Tracker is BASE and replay==baseline['clips'][key]['arms'])
        need(len(instances)==3)
        details={}
        for a,tr in zip('ABC',instances,strict=True):
            need(not tr.hits and not tr.active and tr.ended==tr.next==replay[a]['ntracks'])
            details[a]=pack(tr.details,replay[a])
        rows[key]=dict(seconds=round(time.perf_counter()-tic,3),details=details,replay=replay)
        print('verified',key,n,rows[key]['seconds'],flush=True)
    return dict(stamp=stamps,clips=rows,seconds=round(time.perf_counter()-start,3),
                human=False,training=False,qualification=False)


def verify(obj):
    need(stamp()==obj['stamp'] and obj['human'] is obj['training'] is obj['qualification'] is False)
    baseline=read(R.HISTORY)
    need(set(obj['clips'])==set(baseline['clips']))
    for name,z in obj['clips'].items():
        need(z['replay']==baseline['clips'][name]['arms'] and set(z['details'])==set('ABC'))
        for a,d in z['details'].items():
            need(set(d)==set(z['replay'][a]['paths']))
            need(pack({k:v['tracks'] for k,v in d.items()},z['replay'][a])==d)
            for k,p in d.items():
                i=p['matched']
                if i is None:
                    print(a,k,'no path')
                    continue
                v=p['tracks'][i]
                full=v['full']
                inside=v['marked_only']
                print(a,k,i,len(v['hits']),v['before'],v['inside'],v['after'],v['exact'],
                      full['stage'],full.get('score'),inside['stage'],inside.get('score'))
    for a in 'ABC':
        c=Counter()
        for z in obj['clips'].values():
            for v in z['details'][a].values():c.update(v['stages'])
        need(sum(c.values())==299)
        print(a,dict(c))
    print('total',obj['seconds'])


if __name__=='__main__':
    if sys.argv[1:]==['--record']:
        need(not OUT.exists())
        obj=execute()
        verify(obj)
        save(OUT,obj)
    elif sys.argv[1:]==['--verify']:
        verify(read(OUT))
    else:
        raise SystemExit(2)
