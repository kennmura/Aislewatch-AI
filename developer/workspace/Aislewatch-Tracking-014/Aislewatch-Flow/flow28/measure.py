from .motion import np
from gr28.score import evaluate,require,label
from gr28.learn import sha,read,save,choice
from pathlib import Path
import sys

def calculate(base,folder):
    pred=read(folder/'frozen.json')
    one,a=label(base,'a'); two,b=label(base,'b')
    init=read(folder/'initial.json')
    records=read(base/'inputs.json')['sha256']
    require(pred['plan']==sha(folder/'PLAN.md') and pred['release'] is False and pred['inputs']==sha(base/'inputs.json'))
    require(sha(folder/'initial.json')==pred['first'] and pred['model']==sha(base/'fit2/model.json'))
    require(all(sha(Path(__file__).with_name(p))==v for p,v in pred['code'].items()))
    require(len(records)==11 and set(records)==set(init)==set(pred['cases'])==set(one)==set(two))
    models=read(base/'fit2/model.json')
    rows={}; stats={}
    for key,r in pred['cases'].items():
        require(r['digest']==records[key])
        A=one[key]['boxes'];B=two[key]['boxes']
        require(init[key]==[A[0],B[0]])
        rows[key]={}
        for arm,end in (('native',119),('sparse',40)):
            case=r[arm]; tracks=case['proposals']
            require(len(case['assisted'])==2 and choice(models,tracks)==case['ranking'])
            out=rows[key][arm]={}
            trials=[evaluate(t,A,B) for t in tracks]
            out['oracle']=max((m['hits'] for m in trials),default=0)
            out['available']=int(any(m['continuous5'] for m in trials))
            out['survive']=sum(t['last']==end for t in case['automatic'])
            out['seeds']=len(case['automatic'])
            out['decisions']={}
            for k,item in case['ranking'].items():
                pick=item['pick']
                m=trials[pick] if pick is not None else evaluate(None,A,B)
                out['decisions'][k]=dict(hit=m['hits'],subsequent=sum(m['checkpoints'][1:]),continuous=m['continuous5'],
                                           missing=int(pick is None),hits=m['checkpoints'])
            for tag,t,first in zip(('assist_a','assist_b'),case['assisted'],init[key]):
                require(np.allclose([v*4 for v in t['initial']],first))
                seq=t['observed']
                require(len(seq)<=41 and (t['last']==end)==(len(seq)==41))
                m=evaluate(dict(boxes=seq+[None]*(41-len(seq)),complete=t['last']==end),A,B)
                out['decisions'][tag]=dict(hit=m['hits'],subsequent=sum(m['checkpoints'][1:]),continuous=m['continuous5'],
                                             missing=int(t['last']<end),hits=m['checkpoints'])
    for arm in ('native','sparse'):
        results=[row[arm] for row in rows.values()]
        summary=stats[arm]={k:sum(t[k] for t in results) for k in ('oracle','available','seeds','survive')}
        for name in results[0]['decisions']:
            summary[name]={k:sum(t['decisions'][name][k] for t in results) for k in ('hit','subsequent','continuous','missing')}
    return dict(pred=sha(folder/'frozen.json'),readings=[a,b],development_only=True,clips=11,points=55,nonseed=44,
                summary=stats,rows=rows,commercial_release=False)
if __name__=='__main__':
    base,folder=map(Path,sys.argv[1:3])
    val=calculate(base,folder)
    if sys.argv[3:]==['--verify']: require(read(folder/'score.json')==val)
    else: save(folder/'score.json',val)
    for k,v in val['summary'].items(): print(k,v)
    for k,v in val['rows'].items():
        print(k,v['native']['oracle'],{n:r['hit'] for n,r in v['native']['decisions'].items()})
