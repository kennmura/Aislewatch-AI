"""Independent contrast proposals. Keep empty, missed, partial tracks and frozen comparator."""
import sys,time,psutil
from pathlib import Path
import cv2 as cv
from .refit import dataset,fit,evalset,split
from .learn import sha,save,read,choice
from .scene import scene
from .edges import additional
from .predict import process

def join(left,right):
    if len(left)!=len(right): raise ValueError('mismatch')
    out=[]
    for a,b in zip(left,right):
        if a['seed']!=b['seed'] or a['positive']!=b['positive']: raise ValueError('case')
        out.append(dict(a,tracks=a['tracks']+b['tracks'],labels=a['labels']+b['labels']))
    return out

def train(base,folder):
    start=time.perf_counter()
    cv.setNumThreads(1)
    folder.mkdir(exist_ok=False)
    common=[]
    for d in ['fit1','fit2']:
        if sha(base/d/'fixtures.json')!=read(base/d/'fit.json')['fixtures']: raise ValueError('features')
        common+=read(base/d/'fixtures.json')
    a=dataset([*range(400),*range(10000,10120)],scene,additional)
    save(folder/'simple.json',a)
    b=dataset([*range(20000,20400),*range(30000,30120)],method=additional)
    save(folder/'varied.json',b)
    union=join(common,a+b)
    tr,val,hard=split(union)
    new=fit(tr)
    prior=read(base/'fit2/model.json')
    save(folder/'model.json',new)
    save(folder/'prior.json',prior)
    result={'model':sha(folder/'model.json'),'prior':sha(folder/'prior.json'),'inputs':[sha(folder/q) for q in ('simple.json','varied.json')],
            'plan':sha(base/'EDGE-PLAN.md'),'code':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},'commercial_release':False}
    result['training']=evalset(new,tr)
    for name,cases,models in [('color',common,prior),('boundaries',a+b,prior),('both',union,prior),('refit',union,new)]:
        _,v,h=split(cases)
        result[name]={'validation':evalset(models,v),'shifted':evalset(models,h)}
        print(name,result[name],flush=True)
    result.update(seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset)
    save(folder/'fit.json',result)

def predict(base,folder,data):
    cv.setNumThreads(1)
    start=time.perf_counter()
    parent=base/'frozen.json'
    if sha(parent)!='248b288f1e4f2a025ec3a3e28bf5a173c92778e8f923144f1d102e670cc74afd': raise ValueError('parent')
    report=read(folder/'fit.json')
    for name,digest in report['code'].items():
        if sha(Path(__file__).with_name(name))!=digest: raise ValueError('code')
    paths={'boundaries':'prior','both':'prior','refit':'model'}
    receipts={k:read(parent) for k in paths}
    for key,src in read(parent)['cases'].items():
        frames,stamps=process(data/(key+'.mp4'),src['digest'])
        if stamps!=src['stamps']: raise ValueError('clock')
        new=additional(frames)
        for variant,which in paths.items():
            if sha(folder/(which+'.json'))!=report[which]: raise ValueError('version')
            row=receipts[variant]['cases'][key]
            row['proposals']=([] if variant=='boundaries' else src['proposals'])+new
            row['ranking']=choice(read(folder/(which+'.json')),row['proposals'])
        print(key,len(new),flush=True)
    for variant,which in paths.items():
        receipt=receipts[variant]
        receipt.update(model=report[which],parent=sha(parent),contrast=sha(__file__),contrast_seconds=time.perf_counter()-start,
                       contrast_peak_bytes=psutil.Process().memory_info().peak_wset,variant=variant)
        save(folder/('pred-'+variant+'.json'),receipt)
if __name__=='__main__':
    {'train':train,'predict':predict}[sys.argv[1]](*map(Path,sys.argv[2:]))
