"""Reconcile every frozen P28 and E22 vote against the same previously inspected journeys."""
from collections import Counter
from pathlib import Path
import sys
from . import points as p
from aisle18.replay import CASES,load,digest,write
from aisle18 import measure
from aisle22 import exclusive_score as es

ARMS=('old','native','ends','rescue','ends_rescue')


def arms(old,row):
    v=old['votes']
    a={name:row[name]['direction'] for name in p.ARMS}
    return dict(old=v['both'],**a,rescue=p.resolve(v,a['native']),ends_rescue=p.resolve(v,a['ends']))


def trace(row):
    for arm in p.ARMS:
        r=row[arm]
        if 'reason' in row:
            if r!={'direction':0,'reverse':0}:raise ValueError('Unsupported verdict')
        else:
            for key in ('forward','back'):
                mat=r[key]
                if len(mat)!=2 or any(len(v)!=2 or any(type(s)!=int or not 0<=s<=40 for s in v) for v in mat):
                    raise ValueError('Invalid point count')
            a,b=p.vote(r['forward']),p.vote(r['back'])
            if r['direction']!=(a if a==b else 0) or r['reverse']!=-r['direction']:
                raise ValueError('Inconsistent motion')
    return row


def compare(out):
    prev=p.e.HERE/'pred'
    prior=es.check(prev)
    if prior!=load(p.e.HERE/'scores.json'):raise ValueError('Modified E22')
    r=load(out/'receipt.json')
    if (r['source']!={n:digest(out/(n+'.json')) for n in ('plan','controls',*CASES)} or
            r['commercial_release'] is not False or load(out/'plan.json')!=p.stamp()):
        raise ValueError('Inputs changed')
    gen=load(out/'controls.json')
    controls={a:{k:Counter() for k in p.KINDS} for a in p.ARMS}
    for (seed,kind),obs in zip(((i,j) for i in p.SEEDS for j in p.KINDS),gen,strict=True):
        if (seed,kind)!=(obs['seed'],obs['kind']):raise ValueError('Unexpected group')
        for a in p.ARMS:
            v=trace(obs)[a]['direction']
            truth=-1 if kind=='reversed' else 1 if kind in ('ordinary','turn','close') else 0
            tag='pending' if v==0 else 'correct' if v==truth else 'unsupported_or_wrong'
            controls[a][kind][tag]+=1
    steps={}
    totals={}
    for k in CASES:
        ref=load(prev/(k+'.json'))
        data=load(out/(k+'.json'))
        if ref['source']!=data['source'] or data['frames']!=30*CASES[k][0]:
            raise ValueError('Source or count changed')
        for old,new in zip(ref['rows'],data['rows'],strict=True):
            if (old['tick'],old['products'])!=(new['tick'],new['products']):
                raise ValueError('Pair schedule changed')
            if old['scale'] is None and 'reason' not in new:raise ValueError('Unsafe comparison')
            key=(k,new['tick'],tuple(new['products']))
            if key in steps:raise ValueError('Duplicate')
            steps[key]=arms(old,trace(new))
        totals[k]={a:dict(Counter(str(v[a]) for (s,t,ids),v in steps.items() if s==k)) for a in ARMS}
    links={r['case']:(Path(r['file']).stem,r['candidate']) for r in measure.read(p.full.HERE/'scores'/'links.csv')
           if r['variant']=='native' and r['five_point']=='1'}
    complete={a:{} for a in ARMS}
    challenges={}
    for entry in load(p.e.c.z.HERE/'sequences.json')['rows']:
        name=entry['case']
        if name not in links:continue
        src,who=links[name]
        stop=round(entry['last']*10)
        if entry['group']=='swapped':
            src2,other=links[entry['other']]
            if src!=src2:raise ValueError('Bad pairing')
            challenges[name]=steps[src,stop,tuple(sorted((who,other)))]
        if entry['group']!='journey':continue
        window=[(t,r) for (s,t,keys),r in steps.items() if s==src and who in keys and round(entry['first']*10)<t<=stop]
        for arm in ARMS:
            complete[arm][name]=dict(count=len(window),pending=[t for t,v in window if v[arm]==0],
                                     contradiction=[t for t,v in window if v[arm]==-1])
    if len(challenges)!=4 or any(len(d)!=19 for d in complete.values()):raise ValueError('Missing cases')
    missed=prior['impacts']['both']['original_misses']
    stats={}
    for arm,d in complete.items():
        held=sorted(name for name,r in d.items() if r['pending'] or r['contradiction'])
        approved=[name for name in d if name not in held]
        if arm=='old' and held!=sorted(prior['impacts']['both']['unresolved']):raise ValueError('Retention changed')
        stats[arm]=dict(remaining=len(approved),no_pair=sum(not row['count'] for row in d.values()),
             withheld=held,original_misses=missed,denominator=len(links)+len(missed),
             supported_directions=sum(v[arm]==1 for v in challenges.values()),
             wrong_directions=sum(v[arm]==-1 for v in challenges.values()),
             by_source={s:sum(links[name][0]==s for name in approved) for s in CASES})
    return dict(arms=stats,steps=totals,controls=controls,paths=complete,pairs=challenges,
                samples=len(steps),input=digest(out/'receipt.json'),analysis=digest(Path(__file__)),
                staff=None,placement=None,commercial_release=False)


if __name__=='__main__':
    out,path=map(Path,sys.argv[1:])
    result=compare(out)
    write(path,result)
    for k,v in result['arms'].items():
        print(k,v['remaining'],v['withheld'],v['supported_directions'],v['wrong_directions'])
    print(result['controls'])
