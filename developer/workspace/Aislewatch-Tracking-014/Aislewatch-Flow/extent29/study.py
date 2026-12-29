import time,psutil,sys
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np,cv2 as cv
from gr28.learn import save,read,sha,choice
from gr28.score import require
from gr28.scene import scene
from gr28.shift import varied
from gr28.tracks import overlap
from join29.prepare import ROOT,P,G,fixture
D=ROOT/'extent29'
STYLES=('combined','single_raw','multi_raw')
def features(boxes):
    require(len(boxes)==9)
    if not any(boxes):return []
    array=np.array([b or [np.nan]*4 for b in boxes],float)
    wh=array[:,2:]-array[:,:2]
    present=np.isfinite(wh).all(1)
    med=np.median(wh[present],axis=0)
    mx=np.max(wh[present],axis=0)
    require(np.all(wh[present]>0))
    return [(int(j),np.concatenate([wh[j],wh[j]/med,wh[j]/mx,med,mx,
                   [wh[j,0]/wh[j,1],med[0]/med[1],present.sum()]])) for j in np.flatnonzero(present)]

def truth(c):
    seed=c['seed']
    _,t=(scene if seed<20000 else varied)(seed)
    return t[::5]

def branch(t,n=0):
    if t.feature[n]<0:return [float(x) for x in t.value[n,:,0]]
    return [int(t.feature[n]),float(t.threshold[n]),branch(t,t.children_left[n]),branch(t,t.children_right[n])]
def apply(model,x):
    x=np.float32(x);answers=[]
    for v in model['trees']:
        while len(v)>2:v=v[2 if float(x[v[0]])<=v[1] else 3]
        answers.append(v)
    return np.mean(answers,axis=0)
def fit(train):
    x=[];y=[]
    for c in train:
        if not c['positive']:continue
        actual=truth(c)
        for t in c['tracks']:
            boxes=t['boxes'][::5]
            for j,u in features(boxes):
                if overlap(actual[j],boxes[j])<.10:continue
                a,b,z,w=actual[j]
                x.append(u);y.append(np.log(np.array([z-a,w-b])/u[:2]))
    reg=ExtraTreesRegressor(n_estimators=12,min_samples_leaf=12,max_depth=6,random_state=29,n_jobs=1).fit(x,y)
    m=dict(rows=len(x),trees=[branch(t.tree_) for t in reg.estimators_])
    np.testing.assert_allclose([apply(m,u) for u in x],reg.predict(x),atol=1e-10)
    return m

def refine(m,boxes):
    out=list(boxes)
    for j,x in features(boxes):
        a,b,c,d=boxes[j]
        dx,dy=(np.clip(np.exp(apply(m,x)),1/1.5,1.5)-1)*x[:2]/2
        out[j]=[max(0,a-dx),max(0,b-dy),min(320,c+dx),min(200,d+dy)]
    return out

def observe(m):
    result={}
    for k,digest in read(P/'freeze.json')['receipts'].items():
        p=P/'records'/(k+'.json')
        require(sha(p)==digest)
        arms=read(p)['arms']
        result[k]={s:[refine(m,t['boxes']) for t in arms[s]['proposals']] for s in STYLES}
    return result

def validate(data,m,ctl):
    rows=dict(n=len(data),positives=0,empty_support=0,empty=0,before=0,after=0,gained=0,lost=0,points_before=0,points_after=0)
    for c in data:
        i=choice({'C':ctl},c['tracks'])['C']['pick']
        if not c['positive']:
            rows['empty_support']+=int(i is not None)
            rows['empty']+=1
            continue
        rows['positives']+=1
        if i is None:continue
        a=truth(c);t=c['tracks'][i];x=t['boxes'][::5]
        ok=[]
        for s,v in zip(('before','after'),(x,refine(m,x))):
            hits=sum(int(overlap(b,y)>=.30) for b,y in zip(v,a))
            rows['points_'+s]+=hits
            ok.append(t['complete'] and hits==9)
            rows[s]+=int(ok[-1])
        rows['gained']+=int(ok[1] and not ok[0])
        rows['lost']+=int(ok[0] and not ok[1])
    return rows
def run(verify):
    cv.setNumThreads(1)
    start=time.perf_counter()
    model=D/'model.json';pred=D/'predictions.json';study=D/'study.json'
    if verify:
        s=read(study)
        require([sha(x) for x in [model,pred,D/'PLAN.md',__file__]]==s['pins'])
        require(observe(read(model))==read(pred))
        print('numeric extent replay passed')
        return
    learn,v,w=fixture()
    m=fit(learn)
    save(model,m)
    require(sha(G/'fit3/model.json')==read(P/'freeze.json')['models'][1])
    ctl=read(G/'fit3/model.json')['learned']
    valid=[validate(x,m,ctl) for x in [v,w]]
    save(pred,observe(m))
    s=dict(pins=[sha(x) for x in [model,pred,D/'PLAN.md',__file__]],validation=valid,rows=m['rows'],
            seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,commercial_release=False)
    save(study,s)
    print(s)
if __name__=='__main__':run(sys.argv[1:]==['--verify'])
