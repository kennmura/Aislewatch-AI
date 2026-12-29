"""Read frozen predictions on retired engineering clips and two rough developer readings."""
from pathlib import Path
import sys, json
from .tracks import observations,overlap,sample
from .learn import read,save,sha,choice

def require(val):
    if not val: raise ValueError('evidence mismatch')

def label(base,suffix):
    path=base.parent/('label28'+suffix)/'labels.json'
    out=read(path)
    for row in out.values():
        require(row['N']==120 and len(row['boxes'])==5)
        for b in row['boxes']:
            if b is None: continue
            x,y,X,Y=b
            require(0<=x<X<=1280 and 0<=y<Y<=800)
    return out,sha(path)

def evaluate(track,a,b):
    boxes=[track['boxes'][j] for j in observations] if track else [None]*5
    raw=[None if box is None else [4*x for x in box] for box in boxes]
    ious=[[overlap(pred,truth) for pred,truth in zip(raw,y)] for y in [a,b]]
    ok=[int(x>=.30 and y>=.30) for x,y in zip(*ious)]
    full=bool(track and track['complete'] and all(v is not None for v in track['boxes']))
    return dict(boxes=raw,ious=ious,checkpoints=ok,a=sum(x>=.30 for x in ious[0]),b=sum(x>=.30 for x in ious[1]),
                hits=sum(ok),all5=int(all(ok)),continuous5=int(all(ok) and full),gap=int(track is not None and not full))

def score(base,predictions,tag='fit1'):
    evidence=read(predictions)
    ids=read(base/'inputs.json')['sha256']
    arms=read(base/tag/'model.json')
    require(sha(base/tag/'model.json')==evidence['model'])
    require(sha(base/'inputs.json')==evidence['inputs'])
    require(evidence['indices']==sample(120) and evidence['commercial_release'] is False)
    a,ha=label(base,'a')
    b,hb=label(base,'b')
    require(set(a)==set(b)==set(evidence['cases'])==set(ids) and len(ids)==11)
    rows={}; report={}
    for key,rec in evidence['cases'].items():
        require(rec['digest']==ids[key])
        require(len(rec['stamps'])==120 and all(abs(t-50*j)<1 for j,t in enumerate(rec['stamps'])))
        require(choice(arms,rec['proposals'])==rec['ranking'])
        l,r=a[key]['boxes'],b[key]['boxes']
        q={'agreement':[overlap(x,y) for x,y in zip(l,r)],'locations':[a[key]['outcome'],b[key]['outcome']],
           'release':[a[key]['released'],b[key]['released']],'arms':{}}
        rows[key]=q
        measures=[evaluate(t,l,r) for t in rec['proposals']]
        q['ceiling']=max((m['hits'] for m in measures),default=0)
        q['continuous_ceiling']=int(any(m['continuous5'] for m in measures))
        for name,decision in rec['ranking'].items():
            i=decision['pick']
            m=measures[i] if i is not None else evaluate(None,l,r)
            q['arms'][name]=m
            counts=report.setdefault(name,dict(a=0,b=0,all_a=0,all_b=0,hits=0,all5=0,continuous5=0,gap=0,none=0,at=[0]*5))
            for k in ('a','b','hits','all5','continuous5','gap'): counts[k]+=m[k]
            counts['all_a']+=int(m['a']==5)
            counts['all_b']+=int(m['b']==5)
            counts['none']+=int(i is None)
            counts['at']=[x+y for x,y in zip(counts['at'],m['checkpoints'])]
    return dict(cases=rows,results=report,clips=11,points=55,readers_agree=sum(v>=.30 for row in rows.values() for v in row['agreement']),
        ceiling=sum(row['ceiling'] for row in rows.values()),full_ceiling=sum(row['ceiling']==5 for row in rows.values()),
        continuous_ceiling=sum(row['continuous_ceiling'] for row in rows.values()),prediction=sha(predictions),
        model=evidence['model'],labels=[ha,hb],commercial_release=False)

if __name__=='__main__':
    base,predictions,out=map(Path,sys.argv[1:4])
    data=score(base,predictions,*sys.argv[4:])
    save(out,data)
    print(json.dumps({k:v for k,v in data.items() if k!='cases'}))
    for k,v in data['cases'].items():
        print(k,v['locations'],v['release'],v['ceiling'],*[m['hits'] for m in v['arms'].values()])
