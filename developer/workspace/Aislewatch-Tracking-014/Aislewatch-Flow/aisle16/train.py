"""Train solely from approved development crops and generated variants."""
from pathlib import Path
import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from tools.pilot_train import real_crops,pattern
from edge.pilot_features import export, infer
from .pairs import desc, pair
import json,tempfile,hashlib,itertools

def train(archive,save):
    import tools.pilot_train as t
    plan=json.loads((t.HERE/'pilot_plan.json').read_text())
    with tempfile.TemporaryDirectory() as td:
        crops=real_crops(archive,plan,Path(td))
    rng=np.random.default_rng(1601)
    inputs=[(i,p,f) for i,p,f,_ in crops]
    for s in plan['fixtures']['train']:
        for j in range(16):
            k=1 if j<12 else [2,3,5,6][j-12]
            inputs.append((k,pattern(rng,k,s),f'generated-{s}-{j}'))
    def augment(p):
        img=cv.resize(p,(36,36))
        # Small scale/affine change, compression noise, partial grip occlusion.
        m=cv.getRotationMatrix2D((18,18),rng.uniform(-38,38),rng.uniform(.78,1.23))
        m[:,2]+=rng.uniform(-5,5,2)
        x=cv.warpAffine(img,m,(36,36),borderMode=cv.BORDER_REFLECT)
        if rng.random()<.45:x[:int(rng.integers(2,11)),:]=rng.integers(40,205,3)
        return np.clip(x*rng.uniform(.72,1.20)+rng.normal(0,6,x.shape)+rng.uniform(-13,13),0,255).astype(np.uint8)
    data=[]
    for i,(k,p,f) in enumerate(inputs):
        if k!=1:continue
        a=desc(p)
        same=[u for u,(cat,_,key) in enumerate(inputs) if cat==1 and f==key and u!=i]
        other=[u for u,(_,_,key) in enumerate(inputs) if f!=key]
        for j in range(45 if same else 12):
            near=inputs[rng.choice(same)][1] if same and j%3==0 else p
            far=inputs[rng.choice(other)][1]
            data.append((pair(a,desc(augment(near))),1))
            data.append((pair(a,desc(augment(far))),0))
    X,Y=map(np.array,zip(*data))
    clf=ExtraTreesClassifier(n_estimators=64,max_depth=11,min_samples_leaf=4,class_weight='balanced',random_state=1601,n_jobs=1)
    clf.fit(X,Y)
    bank={}
    export(clf,'links',bank)
    assert np.max(np.abs(infer(bank['links'],X)-clf.predict_proba(X)))<1e-4
    np.savez_compressed(save,**bank)
    print(json.dumps(dict(inputs=len(inputs),real=len(crops),pairs=len(Y),training_groups=len(set(r[2] for r in crops)),sha256=hashlib.sha256(Path(save).read_bytes()).hexdigest())))
if __name__=='__main__':
    import sys
    cv.setNumThreads(1)
    if Path(sys.argv[2]).exists():raise FileExistsError('Choose a fresh numerical output (.npz)')
    train(Path(sys.argv[1]).expanduser(),sys.argv[2])
