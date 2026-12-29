"""Offline domain-shift study, no external training material."""
from pathlib import Path
import sys,time,psutil
import numpy as np
import cv2 as cv
from sklearn.ensemble import ExtraTreesClassifier
from .learn import read,save,sha,trees,infer,choice
from .tracks import observations,overlap,names,movement,proposals
from .shift import varied

def dataset(seeds,generator=varied,method=proposals):
    out=[]
    for i,seed in enumerate(seeds):
        im,gt=generator(seed)
        tracks=method(im)
        labels=[int(all(overlap(gt[j],t['boxes'][j])>=.3 for j in observations)) for t in tracks]
        out.append(dict(seed=seed,positive=gt[0] is not None,tracks=tracks,labels=labels))
        if (i+1)%40==0: print(seed,'finished',flush=True)
    return out

def fit(training):
    features=np.array([t['features'] for c in training for t in c['tracks']])
    labels=np.array([y for c in training for y in c['labels']])
    if len(set(c['seed'] for c in training))!=len(training) or sum(labels)<10: raise ValueError('fit data')
    models={}
    for key,ix in [('learned',list(range(len(names)))),('no_motion',[i for i in range(len(names)) if i not in movement])]:
        clf=ExtraTreesClassifier(n_estimators=80,max_depth=8,min_samples_leaf=3,random_state=283,n_jobs=1).fit(features[:,ix],labels)
        model={'index':ix,'forest':trees(clf),'names':names}
        manual=[infer(model,tr) for c in training for tr in c['tracks']]
        np.testing.assert_allclose(manual,clf.predict_proba(features[:,ix])[:,1],atol=1e-8)
        models[key]=model
    return models

def evalset(models,data):
    ans={key:dict(positive=0,empty=0,hit=0,continuous=0,empty_supported=0,empty_complete=0,ceiling=0) for key in ['rule',*models]}
    for case in data:
        for key,out in choice(models,case['tracks']).items():
            s=ans[key]; i=out['pick']
            yes=i is not None
            full=yes and case['tracks'][i]['complete']
            if case['positive']:
                s['positive']+=1
                s['ceiling']+=int(any(case['labels']))
                s['hit']+=int(yes and case['labels'][i])
                s['continuous']+=int(full and case['labels'][i])
            else:
                s['empty']+=1
                s['empty_supported']+=int(yes)
                s['empty_complete']+=int(full)
    return ans

def split(cases):
    training=[]; validation=[]; hard=[]
    for case in cases:
        seed=case['seed']
        if 0<=seed<400 or 20000<=seed<20400: training.append(case)
        elif 10000<=seed<10120: validation.append(case)
        elif 30000<=seed<30120: hard.append(case)
        else: raise ValueError('unexpected seed')
    if (len(training),len(validation),len(hard))!=(800,120,120) or len(set(c['seed'] for c in cases))!=1040:
        raise ValueError('split')
    return training,validation,hard

def train(base,folder):
    cv.setNumThreads(1)
    start=time.perf_counter()
    folder.mkdir(exist_ok=False)
    first=base/'fit1'
    old=read(first/'fit.json')
    if sha(first/'fixtures.json')!=old['fixtures'] or sha(first/'model.json')!=old['model']: raise ValueError('control')
    fresh=dataset([*range(20000,20400),*range(30000,30120)])
    save(folder/'fixtures.json',fresh)
    tr,val,hard=split(read(first/'fixtures.json')+fresh)
    arms=fit(tr)
    save(folder/'model.json',arms)
    arms=read(folder/'model.json')
    previous=read(first/'model.json')
    all_models={**arms,**{'old_'+k:v for k,v in previous.items()}}
    report=dict(training=evalset(arms,tr),validation=evalset(all_models,val),shifted=evalset(all_models,hard),
                model=sha(folder/'model.json'),fixtures=sha(folder/'fixtures.json'),parent=sha(first/'fit.json'),
                code={k:sha(Path(__file__).with_name(k)) for k in [*old['code'],'shift.py','refit.py']},
                seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,commercial_release=False)
    save(folder/'fit.json',report)
    print(report['validation'],report['shifted'],flush=True)

def rerank(base,folder,path):
    receipt=read(base/'frozen.json')
    digest=sha(base/'frozen.json')
    if digest!='248b288f1e4f2a025ec3a3e28bf5a173c92778e8f923144f1d102e670cc74afd': raise ValueError('parent changed')
    report=read(folder/'fit.json')
    if sha(folder/'model.json')!=report['model']: raise ValueError('changed model')
    start=time.perf_counter()
    models=read(folder/'model.json')
    for row in receipt['cases'].values():
        row['ranking']=choice(models,row['proposals'])
    receipt.update(model=report['model'],parent=digest,rerank=sha(__file__),rerank_seconds=time.perf_counter()-start)
    save(path,receipt)
    print(sha(path))
if __name__=='__main__':
    {'train':train,'rerank':rerank}[sys.argv[1]](*map(Path,sys.argv[2:]))
