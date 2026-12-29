"""Train on the original 90 development videos or audit without changing weights.

Usage from the Aislewatch-Flow root:
    python -m tools.train_temporal fit /path/to/Videos/Lab new-fit
    python -m tools.train_temporal audit /path/to/Videos/Lab new-audit
The audit uses edge/temporal-model.json unless --model points to another fit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from pathlib import Path
from threading import Event
import json

import numpy as np
from edge import temporal, interaction_ml as original, vision
from tools import view_policy
from tools.lab_motion import summarize
from tools.train_paths import mnnit, digest

RIDGE = .03
HARD_WEIGHT = 3.
SHRINK = .25


def linear(X, y, weights):
    """Weighted ridge on center views, standardized within each training set."""
    if not len(X) == len(y) == len(weights) or set(y) != {0, 1}:
        raise ValueError("Both classes are required.")
    if X.shape[1:] != (5, sum(temporal.LENGTHS)) or not np.all(weights > 0):
        raise ValueError("Invalid training matrix or weights.")
    means, scales, parts = [], [], []
    for x in np.split(X[:, 0].astype(float), np.cumsum(temporal.LENGTHS)[:-1], axis=1):
        mean, sd = x.mean(0), x.std(0)
        scale = sd + .1 * sd.mean() + 1e-6
        z = (x - mean) / scale
        norm = max(1e-12, np.sqrt(np.mean(z*z) * x.shape[1] * len(temporal.LENGTHS)))
        means.append(mean)
        scales.append(scale * norm)
        parts.append(z / norm)
    Z = np.column_stack(parts)
    coef = np.linalg.solve(Z @ Z.T + np.diag(RIDGE / weights), 2. * y - 1.)
    w = (Z.T @ coef) / np.concatenate(scales)
    return w, -float(np.concatenate(means) @ w)


def mine(X, y, groups):
    """Only negatives that triggered a pilot trained on other groups get extra weight."""
    if len(np.unique(groups)) < 2:
        raise ValueError("At least two groups are required for mining.")
    pilot = np.empty(len(y))
    for g in np.unique(groups):
        train = groups != g
        w, b = linear(X[train], y[train], np.ones(train.sum()))
        pilot[~train] = view_policy.second(X[~train] @ w + b)
    return (y == 0) & (pilot >= 0)


def train(X, y, groups, weighted=True):
    hard = mine(X, y, groups) if weighted else np.zeros(len(y), dtype=bool)
    return linear(X, y, np.where(hard, HARD_WEIGHT, 1.)), hard


def calibrate(X, y, groups, weighted=True):
    """Neither pilot nor weighted fit receives the current calibration group."""
    scores = np.empty(len(y))
    for g in np.unique(groups):
        tr = groups != g
        model, _ = train(X[tr], y[tr], groups[tr], weighted)
        scores[~tr] = temporal.margin(X[~tr], (*model, 0.))
    # Reduce dependence on a small number of near-boundary clips.
    cutoff = SHRINK * view_policy.threshold(scores, y)
    model, hard = train(X, y, groups, weighted)
    return (*model, cutoff), hard, scores - cutoff


def grouped(X, y, ids, weighted=True):
    folds = np.minimum((ids - 1) // 18, 4)
    scores, cuts = np.empty(len(y)), np.empty(len(y))
    for group in range(5):
        tr = folds != group
        model, _, _ = calibrate(X[tr], y[tr], folds[tr], weighted)
        scores[~tr] = temporal.margin(X[~tr], model)
        cuts[~tr] = model[-1]
    return scores, cuts, folds


def changes(groups, y, old, scores, comparison=False):
    """Count paired changes without changing the fitted decision rule."""
    records = []
    labels = ["comparison"] if comparison else [*range(5), "all"]
    for label in labels:
        selected = groups == label if isinstance(label, int) else np.ones(len(y), bool)
        before = (old[selected] >= 0) == y[selected]
        after = (scores[selected] >= 0) == y[selected]
        records.append(dict(group=label+1 if isinstance(label, int) else label,
                            n=len(before), legacy=int(before.sum()), temporal=int(after.sum()),
                            fixed=int((after & ~before).sum()), new_errors=int((before & ~after).sum())))
    return records


def replay(clip, model):
    obj = temporal.Review(model=model)
    for i, raw in enumerate(vision._frames(str(clip.path), False, Event())):
        obj.step(raw, i)
    X = obj.features()
    if not model:
        return X
    event = obj.finish()
    return X, obj.score, event is not None


def fit(clips, X, y, ids, out):
    if len(y) != 90 or np.any(ids > 45):
        raise ValueError("Fit on development clips only.")
    (w, b, cut), hard, scores = calibrate(X, y, (ids - 1) // 9)
    model = out / temporal.MODEL.name
    payload = dict(version=temporal.VERSION, training="MNNIT lab IDs 1–45. See NOTICE.md.",
                   ridge=RIDGE, hard_weight=HARD_WEIGHT, cutoff_shrink=SHRINK,
                   cutoff=cut, bias=b, weights=w.tolist())
    with model.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
    view_policy.table(out/"development.csv", [
        dict(recording=c.name, acted_concealment=c.label, fold=int((i-1)//9)+1,
             margin=float(s), review_cue=int(s>=0), hard_negative=int(h), video_sha256=digest(c.path))
        for c, i, s, h in zip(clips, ids, scores, hard)])
    stats = dict(development=summarize(y, scores), cutoff=cut, hard_negatives=int(hard.sum()),
                 model_sha256=digest(model), status="Exploratory development and cutoff selection")
    view_policy.save(out/"development.json", stats)
    print(json.dumps(stats))


def audit(clips, X, y, ids, runs, out, path):
    dev, test = ids <= 45, ids > 45
    if dev.sum() != 90 or test.sum() != 89:
        raise ValueError("Expected the original 90/89 allocation.")
    model = temporal.load(path)
    refit, _, _ = calibrate(X[dev], y[dev], (ids[dev]-1)//9)
    for a, b in zip(model, refit):
        np.testing.assert_allclose(a, b, atol=1e-6)
    scores = temporal.margin(X, model)
    np.testing.assert_allclose(scores, [r[1] for r in runs], atol=1e-7)
    np.testing.assert_array_equal(scores >= 0, [r[2] for r in runs])
    unweighted, _, _ = calibrate(X[dev], y[dev], (ids[dev]-1)//9, False)
    control = temporal.margin(X, unweighted)
    legacy = X[:, :, :sum(original.LENGTHS)]
    w, b = original.load()
    old = view_policy.second(legacy @ w + b) - original.cutoff()
    view_policy.table(out/"comparison.csv", [
        dict(recording=c.name, acted_concealment=c.label, motion_012_margin=float(o),
             temporal_margin=float(s), unweighted_margin=float(a), review_cue=int(s>=0),
             outcome=("T" if int(s>=0)==c.label else "F")+("P" if s>=0 else "N"),
             video_sha256=digest(c.path))
        for c, o, s, a in zip(clips, old, scores, control) if c.split == "test"])
    grouped_scores, cuts, folds = grouped(X, y, ids)
    unweighted_scores, _, _ = grouped(X, y, ids, False)
    base_metrics = view_policy.nested(legacy, y, ids, clips, out)
    with (out/"grouped-policy.csv").open(encoding="utf-8", newline="") as stream:
        prior = np.array([float(row["net_margin"]) for row in csv.DictReader(stream)])
    view_policy.table(out/"folds.csv", changes(folds, y, prior, grouped_scores)
                      + changes(None, y[test], old[test], scores[test], comparison=True))
    view_policy.table(out/"grouped-temporal.csv", [
        dict(recording=c.name, acted_concealment=c.label, fold=int(f)+1, cutoff=float(t),
             temporal_margin=float(s), unweighted_margin=float(a), review_cue=int(s>=0))
        for c, f, t, s, a in zip(clips, folds, cuts, grouped_scores, unweighted_scores)])
    results = dict(comparison=dict(motion_012=summarize(y[test], old[test]),
                                  temporal=summarize(y[test], scores[test]),
                                  without_mining=summarize(y[test], control[test])),
                   grouped=dict(motion_012=base_metrics, temporal=summarize(y, grouped_scores),
                                without_mining=summarize(y, unweighted_scores)),
                   model_sha256=digest(path), replayed=len(y), all_decisions_match=True,
                   status="Known lab benchmark. No independently held-out store or destination labels.")
    view_policy.save(out/"audit.json", results)
    print(json.dumps(results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "audit"))
    p.add_argument("lab", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=range(1,9))
    p.add_argument("--model", type=Path, default=temporal.MODEL)
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    fitting = args.action == "fit"
    model = () if fitting else temporal.load(args.model)
    clips = sorted((c for c in mnnit(args.lab) if not fitting or c.split != "test"),
                   key=lambda c: (int(c.group[3:]), c.label))
    y = np.array([c.label for c in clips])
    ids = np.array([int(c.group[3:]) for c in clips])
    args.output.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(partial(replay, model=model), clips))
    if fitting:
        fit(clips, np.stack(runs), y, ids, args.output)
    else:
        audit(clips, np.stack([r[0] for r in runs]), y, ids, runs, args.output, args.model)


if __name__ == "__main__":
    main()
