"""Retrospective diagnostics. Keep supplied starting boxes outside the automatic arms."""
import sys
from pathlib import Path
from collections import Counter
from .follow import ARMS
from gr28.learn import sha,read,choice,save
from gr28.score import evaluate,label,require

def score(base,prior,folder):
    pred=read(folder/'frozen.json')
    require(pred['release'] is False and pred['plan']==sha(folder/'PLAN.md'))
    require(all(sha(Path(__file__).with_name(n))==v for n,v in pred['code'].items()))
    require(pred['control']==sha(prior/'frozen.json') and pred['model']==sha(base/'fit2/model.json'))
    models=read(base/'fit2/model.json'); history=read(prior/'frozen.json')
    first,ha=label(base,'a'); second,hb=label(base,'b')
    require(set(first)==set(second)==set(pred['cases'])==set(history['cases']) and len(first)==11)
    table={}; totals={}
    for arm in ARMS:
        results=table[arm]={}
        totals[arm]=tot=dict(oracle=0,available=0,seeds=0,stops=Counter())
        for k,r in pred['cases'].items():
            a=first[k]['boxes']; b=second[k]['boxes']
            case=r[arm]; tracks=case['proposals']
            require(r['digest']==history['cases'][k]['digest'])
            require(sum(case['outcomes'].values())==len(history['cases'][k]['native']['automatic']))
            require(len(case['assisted'])==2 and choice(models,tracks)==case['ranking'])
            tot['stops'].update(case['outcomes'])
            tot['seeds']+=sum(case['outcomes'].values())
            options=[evaluate(t,a,b) for t in tracks]
            tot['oracle']+=max((m['hits'] for m in options),default=0)
            tot['available']+=int(any(m['continuous5'] for m in options))
            decisions=results[k]={}
            for name,item in case['ranking'].items():
                pick=item['pick']
                v=options[pick] if pick is not None else evaluate(None,a,b)
                decisions[name]=dict(v,withheld=int(pick is None))
            for readname,row,gt in zip(('assist_a','assist_b'),case['assisted'],[a,b]):
                obs=row['observed']
                require(row['initial']==[round(x/4) for x in gt[0]] and 1<=len(obs)<=41)
                require((row['last']==119)==(len(obs)==41))
                v=evaluate(dict(boxes=obs+[None]*(41-len(obs)),complete=row['last']==119),a,b)
                decisions[readname]=dict(v,withheld=int(row['last']<119))
            for name,m in decisions.items():
                cnt=tot.setdefault(name,Counter())
                for column in ['hits','a','b','all5','continuous5','gap','withheld']:
                    cnt[column]+=m[column]
                cnt['subsequent']+=sum(m['checkpoints'][1:])
        require(tot['seeds']==754)
    return dict(scores=table,summary=totals,points=55,nonseed=44,clips=11,readings=[ha,hb],
                predictions=sha(folder/'frozen.json'),commercial_release=False)
if __name__=='__main__':
    base,prior,folder=map(Path,sys.argv[1:4])
    res=score(base,prior,folder)
    if sys.argv[4:]==['--verify']: require(read(folder/'score.json')==res)
    else: save(folder/'score.json',res)
    for arm,s in res['summary'].items():
        print(arm,s['oracle'],s['available'],s['stops'])
        for name in ('rule','learned','no_motion','assist_a','assist_b'):
            print(name,s[name]['continuous5'],s[name]['hits'],s[name]['subsequent'],s[name]['withheld'])
