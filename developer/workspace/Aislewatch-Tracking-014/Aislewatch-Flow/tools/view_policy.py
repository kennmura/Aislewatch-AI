"""Calibrate on development only, then audit the updated app on the Video Edition.

The updated policy was chosen after the original benchmark was scored. Neither
these comparisons nor the supplementary cross-validation replace a new test set.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from threading import Event

import numpy as np
from edge import interaction_ml as ml, vision
from tools.lab_motion import fit, summarize
from tools.replay_lab import replay
from tools.train_paths import mnnit

TARGET_RECALL = .90


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(data, indent=2)+"\n")


def table(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def extract(c):
    detector = ml.Review(model=(), original=True)
    for i,raw in enumerate(vision._frames(str(c.path),False,Event())):
        detector.step(raw,i)
    return np.stack([np.concatenate(r) for r in ml.views(detector.tiles)])


def train(X,y):
    center = [np.split(row[0], np.cumsum(ml.LENGTHS)[:-1]) for row in X]
    return fit(center,y)


def cv(X, y, fold):
    out = np.zeros(X.shape[:2])
    for f in np.unique(fold):
        tr = fold!=f
        w,b = train(X[tr],y[tr])
        out[~tr] = X[~tr] @ w + b
    return out


def threshold(scores, y):
    positives = np.sort(scores[y==1])
    return float(positives[len(positives)-math.ceil(TARGET_RECALL*len(positives))])


def second(pred):
    return np.sort(pred[:,:5], axis=1)[:,-2]


def calibrate(clips, args):
    if len(clips)!=90 or any(c.split=="test" for c in clips):
        raise ValueError("Use only the 90 development clips.")
    y = np.array([c.label for c in clips])
    fold = np.array([(int(c.group[3:])-1)//9 for c in clips])
    with ThreadPoolExecutor(args.jobs) as pool:
        X = np.stack(list(pool.map(extract,clips)))
    w,b = train(X,y)
    w0,b0 = ml.load(args.model)
    np.testing.assert_allclose(np.append(w,b), np.append(w0,b0), atol=1e-6)
    s = second(cv(X,y,fold))
    cut = threshold(s,y)
    payload = dict(policy="two-of-five-v1", threshold=cut, development_recall_target=TARGET_RECALL,
                   model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    save(args.out/ml.POLICY.name, payload)
    print(json.dumps(payload))


def alternatives(dev,test,y0,y1):
    def choices(p):
        return [p[:,0], p[:,:5].mean(1), np.median(p[:,:5], axis=1),
                second(p), p[:,:5].max(1), p.mean(1)]
    labels = ["center", "mean5", "median5", "two-of-five", "any-of-five", "mean9"]
    out = []
    for name,d,t in zip(labels,choices(dev),choices(test)):
        for rule,cut in [("zero",0.),("development 90% sensitivity",threshold(d,y0))]:
            out.append(dict(aggregation=name,policy=rule,threshold=cut,
                            dev_accuracy=summarize(y0,d-cut)["accuracy"],
                            **summarize(y1,t-cut)))
    return out


def nested(X,y,ids,clips,out):
    # For each block, all weights AND the 90% operating point are re-estimated
    # on other blocks. The selected method itself is still exploratory.
    folds = np.minimum((ids-1)//18,4)
    scores = np.zeros(len(y))
    thresholds = []
    for f in range(5):
        tr = folds!=f
        oof = second(cv(X[tr],y[tr],folds[tr]))
        cut = threshold(oof,y[tr])
        thresholds.append(cut)
        w,b = train(X[tr],y[tr])
        scores[~tr] = second(X[~tr]@w+b)-cut
    table(out/"grouped-policy.csv", [
        dict(recording=c.name,fold=int(f)+1,acted_concealment=c.label,
             cutoff=thresholds[f],net_margin=float(s),review_cue=int(s>=0))
        for c,f,s in zip(clips,folds,scores)])
    return summarize(y,scores)


def audit(clips, args):
    with args.baseline.open(encoding="utf-8-sig") as f:
        original = {r["recording"]:r for r in csv.DictReader(f)}
    if set(original)!={c.name for c in clips if c.split=="test"}:
        raise ValueError("Expected original comparison table for the same 89 recordings.")
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(partial(replay,updated=True),clips))
    X = np.stack([v[0] for v in rows])
    y = np.array([c.label for c in clips])
    ids = np.array([int(c.group[3:]) for c in clips])
    development = ids<=45
    y0,y1 = y[development],y[~development]
    dev = cv(X[development],y0,(ids[development]-1)//9)
    cut = ml.cutoff()
    if not np.isclose(cut,threshold(second(dev),y0),atol=1e-5):
        raise ValueError("Policy cutoff differs from development result on this decoder.")
    w,b = ml.load()
    batch = X@w+b
    scores = second(batch)-cut
    np.testing.assert_allclose(scores, [row[1] for row in rows], atol=1e-7)
    np.testing.assert_array_equal(scores>=0, [row[2] for row in rows])
    results = []
    for c,s in zip(clips,scores):
        if c.split!="test":
            continue
        src = original[c.name]
        if int(src["acted_concealment"])!=c.label:
            raise ValueError("Baseline label differs.")
        oc = ("T" if int(s>=0)==c.label else "F")+("P" if s>=0 else "N")
        results.append(dict(recording=c.name, acted_concealment=c.label,
                            original_cue=int(src["review_cue"]), review_cue=int(s>=0),
                            outcome=oc, margin=round(float(s),8)))
    table(args.out/"review.csv",results)
    table(args.out/"variants.csv",alternatives(dev,batch[~development],y0,y1))
    report = dict(development=summarize(y0,second(dev)-cut),
                  comparison=summarize(y1,scores[~development]),
                  nested_grouped=nested(X,y,ids,clips,args.out),
                  policy_sha256=hashlib.sha256(ml.POLICY.read_bytes()).hexdigest(),
                  replayed=len(rows), all_decisions_agree=True, evidence_exports=sum(r[2] for r in rows))
    save(args.out/"report.json",report)
    print(json.dumps(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["calibrate","audit"])
    p.add_argument("lab", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=ml.MODEL, help="Center weights to check in calibrate")
    p.add_argument("--baseline", type=Path, default=Path("../Test-Results/sequence-results.csv"))
    p.add_argument("--jobs", type=int, default=2, choices=range(1,9))
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    clips = sorted(mnnit(args.lab), key=lambda c:(int(c.group[3:]),c.label))
    args.out.mkdir(exist_ok=False,parents=True)
    if args.action=="calibrate":
        calibrate([c for c in clips if c.split!="test"],args)
    else:
        audit(clips,args)


if __name__=="__main__":
    main()
