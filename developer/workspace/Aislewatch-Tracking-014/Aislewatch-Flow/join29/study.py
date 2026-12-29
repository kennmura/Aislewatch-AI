"""Generate only numeric predictions. No input labels from public clips."""
import time,sys,psutil
import numpy as np
import cv2 as cv
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from gr28.tracks import overlap
from gr28.scene import scene
from gr28.shift import varied
from gr28.learn import read,save,sha,choice
from gr28.score import require
from .prepare import G,P,BASE,fixture,old,validate

def candidates(tracks):
    parts=[]; whole=[]
    for i,t in enumerate(tracks):
        x=t['boxes']
        require(len(x)==41 and t['complete']==all(x))
        if t['complete']:whole.append(([i],x))
        else:parts.append((i,x,{j for j,a in enumerate(x) if a}))
    for a,(i,x,u) in enumerate(parts):
        for j,y,v in parts[a+1:]:
            if len(u|v)!=41 or len(u&v)<3:continue
            if any(overlap(x[k],y[k])<.5 for k in u&v):continue
            whole.append(([i,j],[b or c for b,c in zip(x,y)]))
    return whole

def describe(boxes):
    a=np.asarray(boxes,dtype=float)
    require(a.shape==(41,4) and np.isfinite(a).all() and np.all(a[:,2:]>a[:,:2]))
    side=a[:,2:]-a[:,:2]
    centers=(a[:,2:]+a[:,:2])*.5
    scale=np.sqrt(side.prod(1))
    delta=np.diff(centers,axis=0)
    speed=np.linalg.norm(delta,axis=1)
    jerk=np.linalg.norm(np.diff(delta,axis=0),axis=1)
    change=np.abs(np.diff(np.log(side),axis=0)).sum(1)
    extent=np.linalg.norm(np.ptp(centers,axis=0))
    net=np.linalg.norm(centers[-1]-centers[0])
    return [float(f) for f in (net,extent,net/(1+speed.sum()),speed.mean(),speed.max(),jerk.mean(),jerk.max(),
       speed[:5].mean(),speed[-5:].mean(),speed[5:-5].mean(),(speed<1.5).mean(),scale.mean(),scale.std()/scale.mean(),
       np.abs(np.log(side[:,0]/side[:,1])).mean(),change.max(),change.mean(),np.linalg.norm(delta/scale[:-1,None],axis=1).max())]

def rows(c):
    seed=c['seed']
    _,gt=(varied if seed>=20000 else scene)(seed)
    require(c['positive']==(gt[0] is not None))
    def passed(x):return all(overlap(a,b)>=.3 for a,b in zip(gt,x))
    return [(ids,describe(x),int(passed(x))) for ids,x in candidates(c['tracks'])]

def train(cases):
    data=[item for c in cases for item in rows(c)]
    y=[row[2] for row in data]
    x=np.array([row[1] for row in data])
    scaler=StandardScaler().fit(x)
    lr=LogisticRegression(max_iter=1000,solver='lbfgs',C=1.,random_state=29).fit(scaler.transform(x),y)
    require(lr.n_iter_[0]<1000 and sum(y)>10)
    m=dict(n=len(x),yes=sum(y),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),w=lr.coef_[0].tolist(),bias=float(lr.intercept_[0]))
    np.testing.assert_allclose([prob(m,t) for t in x],lr.predict_proba(scaler.transform(x))[:,1],atol=1.e-10)
    return m

def prob(m,x):
    z=((np.asarray(x)-m['mean'])/m['scale'])@m['w']+m['bias']
    return float(1/(1+np.exp(-np.clip(z,-500,500))))

def choose(m,items,merge):
    opts=[(prob(m,x),-i) for i,(ids,x,_) in enumerate(items) if merge or len(ids)==1]
    p,ix=max(opts,default=(0.,0))
    return -ix if p>=.5 else None

def evaluate(m,cases,control):
    stats={k:dict(positive=0,matched=0,missed=0,wrong=0,empty=0,empty_support=0,any_match=0) for k in ['control','motion','joined']}
    for c in cases:
        xs=rows(c)
        old_pick=choice({'C':control},c['tracks'])['C']['pick']
        for k,b in stats.items():
            joined=k=='joined'
            if k=='control':
                i=next((j for j,r in enumerate(xs) if r[0]==[old_pick]),None)
            else:i=choose(m,xs,joined)
            if c['positive']:
                b['positive']+=1
                b['any_match']+=int(any(ok for ids,_,ok in xs if joined or len(ids)==1))
                b['missed' if i is None else 'matched' if xs[i][2] else 'wrong']+=1
            else:
                b['empty']+=1
                b['empty_support']+=int(i is not None)
    return stats

def probes(m):
    g1=read(BASE/'g1.json')
    require(g1['source']==read(P/'freeze.json')['inputs']['g1'] and g1['indices']==read(P/'records/g1.json')['indices'])
    out={}
    for k,ts in {**old(),'g1':g1['proposals']}.items():
        validate(k,ts)
        paths=candidates(ts)
        xs=[(ids,describe(boxes),None) for ids,boxes in paths]
        out[k]=dict(observations=[dict(ids=ids,boxes=boxes[::5],full=True) for ids,boxes in paths],
                    motion=choose(m,xs,False),joined=choose(m,xs,True))
    return out

def run(verify):
    cv.setNumThreads(1)
    start=time.perf_counter()
    fitpath=BASE/'model.json'
    preds=BASE/'predictions.json'
    record=BASE/'study.json'
    if verify:
        result=read(record)
        require(result['code']==sha(__file__) and result['model']==sha(fitpath) and result['plan']==sha(BASE/'PLAN.md'))
        require(result['predictions']==sha(preds) and probes(read(fitpath))==read(preds))
        print('verified frozen geometry and predictions',len(read(preds)))
        return
    training,a,b=fixture()
    print('seeds',len(training),len(a),len(b),flush=True)
    model=train(training)
    save(fitpath,model)
    print('train',model['n'],model['yes'],flush=True)
    require(sha(G/'fit3/model.json')==read(P/'freeze.json')['models'][1])
    control=read(G/'fit3/model.json')['learned']
    scores=[evaluate(model,group,control) for group in (a,b)]
    save(preds,probes(model))
    result=dict(model=sha(fitpath),plan=sha(BASE/'PLAN.md'),code=sha(__file__),predictions=sha(preds),validation=scores,
        peak_bytes=psutil.Process().memory_info().peak_wset,seconds=time.perf_counter()-start,commercial_release=False)
    save(record,result)
    print(result)
if __name__=='__main__':run(sys.argv[1:]==['--verify'])
