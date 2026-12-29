"""Evaluate generated fixture controls only. Real-world training/claims forbidden."""
import sys,time,psutil,cv2 as cv
from collections import Counter
from pathlib import Path
from gr28.scene import scene
from gr28.shift import varied
from gr28.learn import save,read,sha,choice
from gr28.tracks import overlap
from gr28.score import require
from join29.prepare import ROOT,fixture,G,P
from .detect import predict
D=ROOT/'region32'
def hits(t,gt):
    vals=[int(overlap(x,b)>=.3) for x,b in zip(t['boxes'],gt,strict=True)]
    return dict(points=sum(vals),nine=sum(vals[::5]),full=int(all(vals)),strict9=int(t['complete'] and all(vals[::5])))
def score(groups,layers,gt,model):
    yes=gt[0] is not None
    result={}
    for k,tracks in groups.items():
        i=choice({'C':model},tracks)['C']['pick']
        counts=[hits(t,gt) for t in tracks]
        obs=hits(dict(boxes=[None]*41,complete=False),gt) if i is None else counts[i]
        result[k]=dict(**obs,positive=int(yes),selected=int(i is not None),empty_support=int(not yes and i is not None),
            proposals=len(tracks),ceiling=max([0]+[x['full'] for x in counts]),best=max([0]+[x['points'] for x in counts]))
    for k in ('base','mser','more','shared'):
        boxes=layers[k] if k!='more' else [a+b for a,b in zip(layers['base'],layers['mser'])]
        for s,restricted in [('all',False),('equal',True)]:
            sizes=[];n=[]
            for j,(row,b) in enumerate(zip(boxes,gt)):
                if restricted:row=row[:min(len(layers['base'][j]),len(layers['mser'][j]))]
                sizes.append(len(row));n.append(int(any(overlap(x,b)>=.30 for x in row)))
            result[k].update({s+'_regions':sum(sizes),s+'_marks':sum(n),s+'_complete':int(all(n))})
    return result
def totals(rows):
    groups={}
    for k,v in rows.items():
        category='shifted' if int(k)>=30000 else 'ordinary'
        values=groups.setdefault(category,{})
        for tag,m in v.items():
            c=values.setdefault(tag,Counter())
            c.update(m)
            c.update(gain=int(m['full'] and not v['base']['full']),loss=int(v['base']['full'] and not m['full']))
    return groups

def suite(target):
    cv.setNumThreads(1)
    ref=G/'fit3/model.json'
    require(sha(ref)==read(P/'freeze.json')['models'][1])
    model=read(ref)['learned']
    _,a,b=fixture()
    rows={}
    start=time.perf_counter()
    for q in a+b:
        seed=q['seed']
        frames,gt=(scene if seed<20000 else varied)(seed)
        groups,layers=predict(frames)
        require(groups['base']==q['tracks'])
        rows[str(seed)]=score(groups,layers,gt,model)
        if len(rows)%20==0: print('done',len(rows),round(time.perf_counter()-start,1),flush=True)
    report=dict(model=sha(ref),code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
         plan=sha(D/'PLAN.md'),summary=totals(rows),rows=rows,seconds=time.perf_counter()-start,
         peak_bytes=psutil.Process().memory_info().peak_wset,qualification=False)
    if target=='--refit':
        old=read(D/'controls.json')
        require(old['rows']==rows and old['summary']==report['summary'])
    else:save(D/target,report)
    for k,r in report['summary'].items():
        for arm,c in r.items():
            print(k,arm,c['full'],c['empty_support'],c['ceiling'],c['equal_marks'],c['all_marks'],c['gain'],c['loss'])
def verify():
    obj=read(D/'controls.json')
    require(set(map(int,obj['rows']))==set(range(10000,10120))|set(range(30000,30120)))
    require(obj['summary']==totals(obj['rows']) and obj['plan']==sha(D/'PLAN.md') and not obj['qualification'])
    require(all(sha(Path(__file__).with_name(k))==h for k,h in obj['code'].items()))
    for k,r in obj['summary'].items():
        require(r['base']['full']==(64 if k=='ordinary' else 47))
        require(r['base']['equal_regions']==r['mser']['equal_regions'])
    print('Reconciled controls',len(obj['rows']))
if __name__=='__main__':
    if sys.argv[1:]==['--verify']:verify()
    elif sys.argv[1:]==['--refit']:suite('--refit')
    elif sys.argv[1:]==['--run']:suite('controls.json')
    else:raise SystemExit(2)
