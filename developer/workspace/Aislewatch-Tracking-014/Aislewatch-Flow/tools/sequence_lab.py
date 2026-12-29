"""Recreate an experimental score from licensed, staged human recordings only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import threading
import numpy as np

from edge import behavior, vision, sequence as seq


def fit(xs,ys):
    x=np.asarray(xs); y=np.asarray(ys)
    mu=x.mean(0)
    scale=x.std(0).clip(.075,None)
    z=(x-mu)/scale
    weights=np.linalg.solve(z.T@z+np.eye(len(mu))*len(x),z.T@(y-.5))
    return dict(version=1,mean=mu.tolist(),scale=scale.tolist(),weights=weights.tolist(),
                training="MNNIT V1 via Kaggle mirror v2, first 45 IDs per label, last 35 samples. CC BY 4.0. See NOTICE.md.")


def trial(root,get):
    data=[]
    hashes=set()
    for path in sorted(root.glob("*/*.mp4"),key=lambda x:int(x.stem.split('-')[-1])):
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            continue
        hashes.add(digest)
        poses=get(path)
        label,pid=path.stem.split('-')
        if label not in ("shoplifting","normal"):
            raise ValueError("Unexpected actor dataset")
        data.append((path,int(pid),int(label=="shoplifting"),poses))
    train=[r for r in data if r[1]<=45]
    if len(train)!=90 or len(data)!=179:
        raise ValueError("Use the documented, complete V2 mirror of the MNNIT data")
    xs=[seq.summarize([seq.sample(p,b,seq.CALIBRATION) for p,b in obs[-seq.WINDOW:]]) for _,_,_,obs in train]
    ys=[r[2] for r in train]
    model=fit(xs,ys)
    results=[]
    for path,num,label,poses in data:
        s=seq.Sequence(seq.CALIBRATION,model)
        hits=[i/5 for i,(p,b) in enumerate(poses) if s.observe(p,b,i)]
        results.append(dict(case=path.stem,train=num<=45,actual=label,hits=hits))
    for which in [True,False]:
        print("Development" if which else "Separate files",
              Counter((r["actual"],bool(r["hits"])) for r in results if r["train"]==which))
    return model,results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--models",type=Path,default=behavior.folder())
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    engine=behavior.Models(args.models.resolve())
    def process(path):
        return [engine.observe(frame) for frame in vision._frames(str(path.resolve()),False,threading.Event())]
    try:
        model,_=trial(args.root,process)
    finally:
        engine.close()
    with args.out.open("x") as f:
        json.dump(model,f)


if __name__=="__main__":
    main()
