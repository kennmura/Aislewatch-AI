"""Fit on generated scenes only. Save plain JSON trees and verify inference parity."""
import time, sys, json, hashlib, platform
from pathlib import Path
import numpy as np, cv2 as cv, scipy, sklearn, psutil
from sklearn.ensemble import ExtraTreesClassifier
from .tracks import names, movement, observations, overlap, proposals
from .scene import scene

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path,data):
    temp=path.with_suffix('.partial')
    with temp.open('x',encoding='utf8') as f:
        json.dump(data,f,separators=(',',':'),allow_nan=False)
    if path.exists(): raise FileExistsError(path)
    temp.rename(path)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def trees(clf):
    assert list(clf.classes_)==[0,1]
    def branch(tree,node):
        if tree.feature[node]<0:
            a=tree.value[node,0]
            return float(a[1]/a.sum())
        return [int(tree.feature[node]),float(tree.threshold[node]),branch(tree,tree.children_left[node]),branch(tree,tree.children_right[node])]
    return [branch(est.tree_,0) for est in clf.estimators_]

def infer(model,track):
    x=np.float32(track['features'])
    p=0.
    for node in model['forest']:
        while isinstance(node,list):
            node=node[2 if float(x[model['index'][node[0]]])<=node[1] else 3]
        p+=node
    return p/len(model['forest'])

def choice(arms,tracks):
    out={}
    for key,model in dict(rule=None,**arms).items():
        scores=[t['rule'] if model is None else infer(model,t) for t in tracks]
        pick=int(np.argmax(scores)) if scores else None
        if pick is not None and model and scores[pick]<.5: pick=None
        out[key]={'pick':pick,'scores':scores}
    return out

def collect(seed):
    frames,truth=scene(seed)
    tracks=proposals(frames)
    labels=[int(all(overlap(truth[j],t['boxes'][j])>=.30 for j in observations)) for t in tracks]
    return dict(seed=seed,positive=truth[0] is not None,labels=labels,tracks=tracks)

def train(folder):
    cv.setNumThreads(1)
    start=time.perf_counter()
    folder.mkdir(exist_ok=False)
    cases=[]
    for i in [*range(400),*range(10000,10120)]:
        cases.append(collect(i))
        if len(cases)%40==0:
            print(len(cases),sum(sum(c['labels']) for c in cases),round(time.perf_counter()-start,2),flush=True)
    save(folder/'fixtures.json',cases)
    fit=cases[:400]; val=cases[400:]
    x=np.array([t['features'] for c in fit for t in c['tracks']])
    y=np.array([l for c in fit for l in c['labels']])
    assert sum(y)>=10
    models={}
    for key,ix in [('learned',list(range(len(names)))),('no_motion',[j for j in range(len(names)) if j not in movement])]:
        clf=ExtraTreesClassifier(n_estimators=80,max_depth=8,min_samples_leaf=3,random_state=283,n_jobs=1).fit(x[:,ix],y)
        model={'forest':trees(clf),'index':ix,'names':names}
        p=[infer(model,t) for c in fit for t in c['tracks']]
        np.testing.assert_allclose(p,clf.predict_proba(x[:,ix])[:,1],atol=1e-8)
        models[key]=model
    save(folder/'model.json',models)
    models=read(folder/'model.json')
    results={}
    for group,data in [('fit',fit),('validation',val)]:
        stats={a:dict(positive=0,empty=0,hit=0,continuous=0,empty_supported=0,empty_complete=0,ceiling=0) for a in ['learned','no_motion','rule']}
        for case in data:
            for a,res in choice(models,case['tracks']).items():
                i=res['pick']; s=stats[a]
                present=i is not None
                continuous=present and case['tracks'][i]['complete']
                if case['positive']:
                    s['positive']+=1
                    s['ceiling']+=int(any(case['labels']))
                    s['hit']+=int(present and case['labels'][i])
                    s['continuous']+=int(continuous and case['labels'][i])
                else:
                    s['empty']+=1
                    s['empty_supported']+=int(present)
                    s['empty_complete']+=int(continuous)
        results[group]=stats
    results.update(train=[0,399],validation_seeds=[10000,10119],positives=int(sum(y)),rows=len(y),
        model=sha(folder/'model.json'),fixtures=sha(folder/'fixtures.json'),
        environment=[platform.python_version(),cv.__version__,np.__version__,scipy.__version__,sklearn.__version__],
        seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,
        code={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},commercial_release=False)
    save(folder/'fit.json',results)
    print(json.dumps(results))
if __name__=='__main__':
    train(Path(sys.argv[1]))
