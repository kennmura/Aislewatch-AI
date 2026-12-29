"""Reproduce the internal store study from tools.eval_item_tracks outputs.

Run python -m tools.train_shelf_evidence REPLAY NEW_OUTPUT
Paired means, single camera and product tracker operate on the same grouped
folds. Nothing learned from a held-out scene enters its fit. This comparison
was developed on the supplied collection. Use fresh stores before deployment.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from edge import shelf_evidence as se
from .eval_item_tracks import save, digest, ARCHIVE


def fit(x,y):
    """Class-balanced L2-penalized least squares. Unpenalized intercept."""
    mu,sd = x.mean(0), np.maximum(.001,x.std(0))
    a = np.c_[np.ones(len(x)), np.clip((x-mu)/sd,-4,4)]
    weight = (.5*len(y)/np.bincount(y))[y]
    reg = np.eye(a.shape[1])*len(y)*2
    reg[0,0] = 0.
    params = np.linalg.solve((a.T*weight)@a+reg,(a.T*weight)@(2*y-1))
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=params[1:].tolist(),
                intercept=float(params[0]),threshold=0.)


def heads(x,y):
    return dict(paired=fit(x.mean(1),y),
                single=fit(x.reshape(-1,x.shape[-1]),np.repeat(y,2)))


def folds(y,seed=None):
    # Each scene is one row, regardless of how many views are present.
    rng = np.random.default_rng(seed) if seed is not None else None
    result = np.empty(len(y),int)
    for label in (0,1):
        ids = np.flatnonzero(y==label)
        if rng is not None:
            rng.shuffle(ids)
        if len(ids)<5:
            raise ValueError("At least five scenes of each class are required.")
        for j,block in enumerate(np.array_split(ids,5)):
            result[block] = j
    return result


def crossfit(x,y,strength,seed=None):
    assignment = folds(y,seed)
    scores = np.empty((len(y),3))
    choices = np.full((len(y),3),-1)
    for fold in range(5):
        train = assignment!=fold
        models = heads(x[train],y[train])
        for i in np.flatnonzero(~train):
            for col,sl in enumerate([slice(None),slice(0,1),slice(1,2)]):
                values = x[i,sl]
                scores[i,col] = se.predict(values.mean(0),models["paired" if col==0 else "single"])
                pick = se.select(values,strength[i,sl],models)
                if pick is not None:
                    choices[i,col] = pick
    return assignment,scores,choices


def metrics(y,p):
    p = np.asarray(p,dtype=bool)
    tp,tn = int(p[y==1].sum()),int((~p[y==0]).sum())
    pos,neg = int(y.sum()),int(len(y)-y.sum())
    return dict(n=len(y),tp=tp,tn=tn,fp=neg-tn,fn=pos-tp,recall=tp/pos,
                specificity=tn/neg,balanced=.5*(tp/pos+tn/neg),
                accuracy=(tp+tn)/len(y))


def read(src):
    with src.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def run(src,out):
    summary = json.loads((src/"item-summary.json").read_text(encoding="utf8"))
    if (summary["archive_sha256"]!=ARCHIVE or
            summary["source_sha256"]["shelf_evidence.py"]!=digest(Path(se.__file__))):
        raise ValueError("Mismatched replay features. Run tools.eval_item_tracks first.")
    entries = read(src/"item-views.csv")
    rows = sorted((r for r in read(src/"item-scenes.csv") if r["paired_test"]=="1"),
                  key=lambda r:r["scene"])
    views = {(r["scene"],int(r["view"])):r for r in entries}
    features = json.loads((src/"features.json").read_text(encoding="utf8"))
    if len(rows)!=141 or len(set(r["scene"] for r in rows))!=141 or len(views)!=342:
        raise ValueError("Incomplete paired store study.")
    data = [[features[r['scene'][6:]+'_'+str(v)] for v in (0,1)] for r in rows]
    if any(d is None for pair in data for d in pair):
        raise ValueError("An eligible view has no valid feature vector. Report separately.")
    x = np.array([[d[0] for d in pair] for pair in data])
    strength = np.array([[d[1][0] for d in pair] for pair in data])
    y = np.array([int(r["take"]) for r in rows])
    tracks = np.array([int(r["either"]) for r in rows],bool)
    prior = np.array([int(r["persistent_either"]) for r in rows],bool)
    length = np.array([int(views[r['scene'],0]["samples"]) for r in rows])
    if x.shape!=(141,2,104) or not np.isfinite(x).all() or y.sum()!=131:
        raise ValueError("Unexpected data matrix.")
    out.mkdir(parents=True,exist_ok=False)
    fold,scores,choices = crossfit(x,y,strength)
    selected = choices[:,0]>=0
    combined = tracks|selected
    single = np.array([[bool(int(views[r["scene"],k]["proposed"]) or
                         int(views[r["scene"],k]["shelf_check"]) or choices[i,k+1]>=0)
                        for k in (0,1)] for i,r in enumerate(rows)])
    predictions = []
    for i,r in enumerate(rows):
        pick = choices[i,0]
        weak = data[i][pick][1] if not tracks[i] and pick>=0 else None
        predictions.append(dict(scene=r["scene"],action=r["action"],take=int(y[i]),
            samples=int(length[i]),fold=int(fold[i])+1,product=int(tracks[i]),
            persistent_or_product=int(prior[i]),paired_score=round(float(scores[i,0]),7),
            paired_review=int(combined[i]),weak_view=int(pick) if weak else "",
            weak_shelf=weak[1] if weak else "",weak_s=weak[2]/5 if weak else "",
            single_review_0=int(single[i,0]),single_review_1=int(single[i,1])))
    save(out/"held-out-scenes.csv",predictions)
    methods = {"product":tracks,"product_and_legacy_cue":prior,"motion_alone":selected,
               "paired_review":combined,"single_0":single[:,0],"single_1":single[:,1]}
    slices = {"all":np.ones(len(y),bool),"equal_length_27_samples":length==27}
    results = {s:{k:metrics(y[m],p[m]) for k,p in methods.items()} for s,m in slices.items()}
    repeats = []
    for seed in range(30):
        _,_,choices = crossfit(x,y,strength,seed)
        repeats.append(dict(seed=seed,**metrics(y,tracks|(choices[:,0]>=0))))
    save(out/"split-sensitivity.csv",repeats)
    model_file = out/"shelf-evidence.json"
    model_file.write_text(json.dumps(dict(version=1,**heads(x,y)),allow_nan=False,indent=2)+"\n",
                          encoding="utf8")
    report = dict(scope="Internal scene-level triage only. No item identity or placement targets.",
        folds="Five contiguous blocks per class in scene order. Both views stay together.",
        sensitivity="Seeds 0-29 reshuffle whole scenes within class. All reuse the same 141 scenes.",
        shuffled_balanced_range=np.percentile([r["balanced"] for r in repeats],[0,50,100]).tolist(),
        feature_sha256=digest(src/"features.json"),script_sha256=digest(Path(__file__)),
        final_refit_sha256=digest(model_file),results=results)
    (out/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    run(args.replay,args.output)
