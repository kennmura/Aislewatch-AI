"""Private diagnostic on known bounds. No fitting or full-record replay."""
from collections import Counter
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from arms34 import study as S, track as T
from gr28.learn import read, save, sha
from gr28.tracks import names

need=S.need
D=S.U/'readout34'
OUT=D/'audit.json'
HISTORY=S.D/'results.json'
STAMP='cf24807522277a8cc8df2a235b3ab52ebb5cb5bd60f01e74253c1877c41de1ef'
STAGES=('uncovered','short','low_extent','below','approved')


def stamp():
    need(sha(HISTORY)==STAMP)
    h=read(HISTORY)
    need(h['hashes']==S.inventory())
    return dict(source=STAMP,versions=h['hashes'],plan=sha(D/'PLAN.md'),script=sha(Path(__file__)),opencv=cv.__version__)


def history():
    data={}
    for rec,row in read(HISTORY)['clips'].items():
        for arm,v in row['arms'].items():
            data[rec+'_'+arm]=dict(paths=v['ntracks'],approved=v['above'],
                raw={key:[r['covered'],r['best']] for key,r in v['paths'].items()},
                scored={key:r['covered'] for key,r in v['scored'].items()})
    return data


def forest(model):
    need(tuple(model['names'])==names and model['index']==list(range(19)) and len(model['forest'])==80)
    ceilings={}
    def maximum(node):
        if not isinstance(node,list):
            return node
        v=max(maximum(node[2]),maximum(node[3]))
        ceilings[id(node)]=v
        return v
    for tree in model['forest']:
        maximum(tree)
    return ceilings


def explain(model,ceilings,out):
    vec=np.float32(out['features'])
    first=Counter()
    total=0.
    for node in model['forest']:
        feature='root'
        while isinstance(node,list):
            if ceilings[id(node)]<.5:
                first[feature]+=1
                break
            j=model['index'][node[0]]
            feature=names[j]
            node=node[2 if float(vec[j])<=node[1] else 3]
        else:
            if node<.5:first[feature]+=1
        while isinstance(node,list):
            j=model['index'][node[0]]
            node=node[2 if float(vec[j])<=node[1] else 3]
        total+=node
    score=T.infer(model,out)
    need(total/len(model['forest'])==score)
    return dict(score=score,first_below=dict(first),trees_below=sum(first.values()))


def inspect(model,ceilings,path):
    s=path[0][0]
    span=path[-1][0]-s+1
    summary=T.summarize([(t-s,b) for t,b in path],span)
    extent=float(np.linalg.norm(np.ptp(np.array([b[:2] for _,b in path]),axis=0)))
    base=dict(points=len(path),span=span,extent=extent)
    if summary is None:
        need(len(path)<6 or extent<12)
        return dict(**base,stage='short' if len(path)<6 else 'low_extent')
    audit=explain(model,ceilings,summary)
    return dict(**base,**audit,stage='approved' if audit['score']>=.5 else 'below',
                features=dict(zip(names,summary['features'])))


class Observe(T.Tracker):
    def __init__(self,model,ceilings,events):
        super().__init__(model)
        self.ceiling=ceilings
        self.events=events
        self.found={}

    def close(self,i):
        p=self.active[i]
        hits=[t for t,d in p if T.overlap(d[8],self.events[t][0])>=.30]
        super().close(i)
        if hits:
            info=inspect(self.model,self.ceiling,p)
            need((info['stage']=='approved')==(i in self.approved))
            self.found[i]=dict(info=info,hits=hits)

    def result(self):
        self.finish()
        reached={t:0 for t in self.events}
        for path in self.found.values():
            grade=STAGES.index(path['info']['stage'])
            for t in path['hits']:reached[t]=max(reached[t],grade)
        best=max(self.found.values(),key=lambda d:len(d['hits']),default=None)
        scores=[z['info']['score'] for z in self.found.values() if 'score' in z['info']]
        return dict(stages=dict(Counter(STAGES[i] for i in reached.values())),
            matched_tracks=len(self.found),eligible_tracks=len(scores),maximum=max(scores,default=None),
            best=len(best['hits']) if best else 0,best_path=best['info'] if best else None,
            best_scored=max([0]+[len(z['hits']) for i,z in self.found.items() if i in self.approved]))


def event(cap,model,ceilings,engine,points):
    trackers={a:Observe(model,ceilings,points) for a in 'ABC'}
    plan=T.plans({'event':points})
    reference=[]
    need(cap.set(cv.CAP_PROP_POS_FRAMES,min(points)))
    for t,(box,_,_) in sorted(points.items()):
        ok,frame=cap.read()
        need(ok and frame.shape==(680,920,3) and cap.get(1)==t+1)
        lab,auto=T.detect(engine,frame)
        for arm,tr in trackers.items():
            tr.step(t,[T.features(lab,b) for b in T.anonymous(auto,plan[arm].get(t,()))])
        reference.append((t,T.features(lab,box)))
    return dict(n=len(points),arms={arm:tr.result() for arm,tr in trackers.items()},
                known_path=inspect(model,ceilings,reference))


def execute():
    cv.setNumThreads(1)
    stamps=stamp()
    model=S.model()
    ceilings=forest(model)
    engine=T.extractor()
    rows={}
    for key in ('merl1','merl10'):
        path,n,events=S.source(key)
        cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        try:
            need(cap.isOpened() and cap.get(5)==30 and cap.get(7)==n)
            for k,points in events.items():
                rows[k]=event(cap,model,ceilings,engine,points)
        finally:
            cap.release()
    return dict(stamp=stamps,history=history(),events=rows,human=False,training=False,qualification=False)


def show(data):
    need(data['stamp']==stamp() and data['history']==history())
    need(data['qualification'] is data['training'] is data['human'] is False)
    need(len(data['events'])==5 and sum(r['n'] for r in data['events'].values())==299)
    for k,r in data['events'].items():
        for a,v in r['arms'].items():
            need(sum(v['stages'].values())==r['n'])
            need(a!='C' or not v['stages'].get('uncovered'))
            print(k,a,v['stages'],v['best'],(v['best_path'] or {}).get('stage'),v['maximum'])
        print(k,'known',r['known_path'])
    for a in 'ABC':
        total=Counter()
        for row in data['events'].values():total.update(row['arms'][a]['stages'])
        print(a,dict(total))


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--record']:
        need(not OUT.exists())
        obj=execute()
        show(obj)
        save(OUT,obj)
    elif args==['--verify']:
        show(read(OUT))
    elif args==['--repeat']:
        need(read(OUT)==execute())
    else:
        raise SystemExit(2)
