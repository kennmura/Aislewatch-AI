"""Fit only on the 90 development clips, or evaluate existing weights read-only.

Run from the project root with python -m tools.lab_motion --help.
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from edge import interaction_ml as ml
from tools.train_paths import mnnit

RIDGE = .03


def fit(X, labels):
    """Standardize inside this fold, normalize each family, then solve ridge.

    Collapse scaling and dual coefficients to a single linear decision rule.
    Neither training videos nor support vectors are required for inference.
    """
    if len(set(labels)) != 2 or len(X) != len(labels):
        raise ValueError("Need clips from both classes.")
    means, scales, design = [], [], []
    for block in zip(*X):
        x = np.stack(block).astype(np.float64)
        mean, sd = x.mean(0), x.std(0)
        scale = sd + .1*sd.mean() + 1e-6
        z = (x-mean)/scale
        norm = max(1e-12, float(np.sqrt(np.mean(z*z)*x.shape[1]*len(ml.LENGTHS))))
        means.append(mean)
        scales.append(scale*norm)
        design.append(z/norm)
    matrix = np.column_stack(design)
    gram = matrix @ matrix.T
    dual = np.linalg.solve(gram+RIDGE*np.eye(len(X)), 2*np.asarray(labels)-1.)
    weights = (matrix.T @ dual)/np.concatenate(scales)
    bias = -float(np.concatenate(means) @ weights)
    np.testing.assert_allclose([ml.margin(row, (weights,bias)) for row in X],
                               gram @ dual, rtol=1e-7, atol=1e-8)
    return weights, bias


def summarize(y, scores):
    pred = np.array(scores) >= 0
    pos = np.array(y) == 1
    tp,fp,tn,fn = (int(np.sum(group)) for group in
                   (pred & pos, pred & ~pos, ~pred & ~pos, ~pred & pos))
    a, b = np.array(scores)[pos,None], np.array(scores)[None,~pos]
    return dict(n=len(y), tp=tp, fp=fp, tn=tn, fn=fn, accuracy=(tp+tn)/len(y),
                precision=tp/max(tp+fp,1), recall=tp/(tp+fn), specificity=tn/(tn+fp),
                auc=float(np.mean((a>b)+.5*(a==b))))


def block(c):
    # Adjacent IDs from both folders are kept together.
    return (int(c.name.rsplit("-",1)[1])-1)//9


def crossfit(clips, X):
    folds = [block(c) for c in clips]
    scores = np.zeros(len(X))
    for f in range(5):
        train = [j for j,k in enumerate(folds) if f != k]
        model = fit([X[j] for j in train], [clips[j].label for j in train])
        for j,k in enumerate(folds):
            if f == k:
                scores[j] = ml.margin(X[j], model)
    return scores


def record(out, clips, scores, model, role):
    y = [c.label for c in clips]
    stats = summarize(y, scores)
    stats.update(split=role, decision="margin >= 0", ridge=RIDGE,
                 model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                 version=ml.VERSION)
    with (out/(role+".csv")).open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["recording","fold","acted_concealment","margin","review_cue","outcome","video_sha256"])
        for c,s in zip(clips,scores):
            result = ("T" if int(s>=0)==c.label else "F") + ("P" if s>=0 else "N")
            w.writerow([c.name, block(c)+1 if role=="development" else "", c.label, f"{s:.9f}",
                        int(s>=0), result, hashlib.sha256(c.path.read_bytes()).hexdigest()])
    (out/(role+".json")).write_text(json.dumps(stats, indent=2)+"\n", encoding="utf8")
    print(json.dumps(stats), flush=True)


def development(clips, X, out):
    if len(clips)!=90 or any(c.split=="test" or block(c)>=5 for c in clips):
        raise ValueError("Development requires exactly the original 90 clips.")
    scores = crossfit(clips, X)
    w, b = fit(X, [c.label for c in clips])
    model = out/ml.MODEL.name
    payload = dict(version=ml.VERSION, training="MNNIT lab IDs 1-45 in both folders, see NOTICE.md",
                   weights=w.tolist(), bias=b)
    with model.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(payload,separators=(",",":"))+"\n")
    loaded = ml.load(model)
    np.testing.assert_allclose([ml.margin(x, loaded) for x in X],
                               [ml.margin(x, (w,b)) for x in X], atol=1e-10)
    record(out, clips, scores, model, "development")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["fit","compare"])
    p.add_argument("lab", type=Path, help="Path to Videos/Lab in the extracted Video Edition")
    p.add_argument("out", type=Path, help="New output directory, never the app or video directory")
    p.add_argument("--model", type=Path, default=ml.MODEL, help="Frozen weights for compare")
    p.add_argument("--jobs", type=int, default=2, choices=range(1,9))
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    compare = args.task=="compare"
    if compare:
        frozen = ml.load(args.model)
    clips = [c for c in mnnit(args.lab) if (c.split=="test")==compare]
    clips.sort(key=lambda c: (int(c.group.split("-")[1]),c.label))
    args.out.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(args.jobs) as workers:
        X = list(workers.map(ml.extract, [c.path for c in clips]))
    if compare:
        if len(clips)!=89:
            raise ValueError("Expected 89 comparison examples.")
        scores = [ml.margin(x, frozen) for x in X]
        record(args.out, clips, scores, args.model, "comparison")
    else:
        development(clips, X, args.out)


if __name__=="__main__":
    main()
