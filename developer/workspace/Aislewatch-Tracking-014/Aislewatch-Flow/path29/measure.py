"""Per-sample metrics, no video or weight fitting. Additional readings never enter the estimator."""
from pathlib import Path
import sys,json
from gr28.learn import read,save,sha,choice
from gr28.score import require
from gr28.tracks import overlap,sample

def readings(root,key,suffix):
    lab=root/('label29'+suffix)
    if key=='g1':
        x=read(lab/'g1.json')
        require(x['frames']==[0,14,28,41,55,69,83,96,110])
        return x['boxes']
    a=read(root/('label28'+suffix)/'labels.json')[key]
    b=read(lab/'labels.json')[key]
    require(a['N']==b['N']==120 and b['frames']==[15,45,75,105])
    result=[None]*9
    result[::2]=a['boxes'];result[1::2]=b['boxes']
    return result

def measure(t,a,b,wh):
    boxes=t['boxes'] if t else [None]*9
    require(len(boxes)==9)
    native=[[v*wh[j%2]/[320,200][j%2] for j,v in enumerate(box)] if box else None for box in boxes]
    ious=[[overlap(x,y) for x,y in zip(native,gt)] for gt in [a,b]]
    ok=[int(min(x,y)>=.3) for x,y in zip(*ious)]
    return dict(at=ok,hits=sum(ok),legacy=sum(ok[::2]),interior=sum(ok[1::2]),full=int(all(ok) and t is not None and t['full']),
                five=int(all(ok[::2]) and t is not None and t['full']),none=int(t is None),observed=sum(x is not None for x in boxes))

def score(base):
    root=base.parent
    receipt=read(base/'freeze.json')
    require(not receipt['qualified'] and receipt['plan']==sha(base/'PLAN.md') and receipt['g1']==sha(base/'g1.json'))
    require(all(sha(Path(__file__).with_name(k))==v for k,v in receipt['code'].items()))
    models={}
    for name,digest,dir_ in zip(('B','C'),receipt['models'],('fit2','fit3')):
        path=root/'gr28'/dir_/'model.json'
        require(sha(path)==digest)
        models[name]=read(path)['learned']
    keys={**read(root/'gr28/inputs.json')['sha256'],'g1':read(base/'g1.json')['sha256']}
    require(receipt['inputs']==keys and set(receipt['receipts'])==set(keys) and len(keys)==12)
    results={};totals={'gr1':{},'g1':{}}
    for k,d in keys.items():
        data=base/'records'/(k+'.json')
        require(sha(data)==receipt['receipts'][k])
        obs=read(data);small=k=='g1'
        require(obs['source']==d and obs['size']==([640,480] if small else [1280,800]))
        require(obs['indices']==([int(i*110/40+.5) for i in range(41)] if small else sample(120)))
        a,b=[readings(root,k,v) for v in 'ab']
        for row in (a,b):
            require(len(row)==9)
            for box in row:
                if box is None: continue
                x,y,u,v=box
                require(0<=x<u<=obs['size'][0] and 0<=y<v<=obs['size'][1])
        results[k]=item={'agreement':[overlap(x,y) for x,y in zip(a,b)],'visible':sum(x is not None and y is not None for x,y in zip(a,b)),'arms':{}}
        require(set(obs['arms'])=={'color','combined','single_raw','single_unique','multi_raw','multi_unique'})
        for style,arm in obs['arms'].items():
            ts=arm['proposals']
            require(choice(models,[dict(features=t['f'],rule=t['rule']) for t in ts])==arm['ranking'])
            if style.endswith('_unique'):
                require(all(t['full'] and t['ambiguity'] is False and t['shared'] is False for t in ts))
            candidates=[measure(t,a,b,obs['size']) for t in ts]
            counts=totals['g1' if small else 'gr1'].setdefault(style,dict(oracle=0,possible=0))
            counts['oracle']+=max((t['hits'] for t in candidates),default=0)
            counts['possible']+=int(any(t['full'] for t in candidates))
            item['arms'][style]={}
            for model,entry in arm['ranking'].items():
                i=entry['pick']
                result=measure(None,a,b,obs['size']) if i is None else candidates[i]
                item['arms'][style][model]=result
                c=counts.setdefault(model,{})
                for col,val in result.items():
                    if col!='at':c[col]=c.get(col,0)+val
    for style,model,ref in [('color','B','score2.json'),('combined','C','fit3/score-refit.json')]:
        legacy=read(root/'gr28'/ref)
        for k,old in legacy['cases'].items():
            m=results[k]['arms'][style][model]
            require(m['at'][::2]==old['arms']['learned']['checkpoints'])
    return dict(labels={str(p.relative_to(root)):sha(p) for folder in ['label28a','label28b','label29a','label29b'] for p in (root/folder).glob('*.json')},
                results=results,stats=totals,predictions=sha(base/'freeze.json'),commercial_release=False)
if __name__=='__main__':
    p=Path(sys.argv[1])
    res=score(p)
    if sys.argv[2:]==['--verify']: require(res==read(p/'score.json'))
    else: save(p/'score.json',res)
    for split,styles in res['stats'].items():
        for name,r in styles.items():
            print(split,name,'available',r['oracle'],r['possible'],{k:(r[k]['hits'],r[k]['five'],r[k]['full'],r[k]['none']) for k in ['rule','B','C']})
    print('reader_agreement',sum(v>=.3 for item in res['results'].values() for v in item['agreement']))
