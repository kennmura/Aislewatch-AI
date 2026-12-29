"""Fit or replay the lab ensemble. Run as a module from the project root.

python -m tools.train_ensemble fit /path/to/Videos/Lab new-fit
python -m tools.train_ensemble audit /path/to/Videos/Lab new-audit
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from threading import Event

import numpy as np

from edge import interaction_ml as original, lab_ensemble as lab, temporal, vision
from tools import train_temporal, view_policy
from tools.lab_motion import summarize
from tools.train_paths import mnnit, digest


RIDGE = .03
HARD_WEIGHT = 3.


def linear(X, y, weights):
    """Center-view ridge with fold-local scaling. Export a single affine map."""
    if (X.shape != (len(y), 5, sum(lab.LENGTHS)) or set(y) != {0, 1}
            or weights.shape != y.shape or not np.all(weights > 0)
            or not np.isfinite(X).all() or not np.isfinite(weights).all()):
        raise ValueError("Invalid training clips, labels or weights.")
    parts, means, scales = [], [], []
    for x in np.split(X[:, 0].astype(float), np.cumsum(lab.LENGTHS)[:-1], axis=1):
        mean, sd = x.mean(0), x.std(0)
        scale = sd + .1 * sd.mean() + 1e-6
        z = (x - mean) / scale
        norm = max(1e-12, np.sqrt(np.mean(z*z) * x.shape[1] * len(lab.LENGTHS)))
        parts.append(z / norm)
        means.append(mean)
        scales.append(scale * norm)
    Z = np.column_stack(parts)
    dual = np.linalg.solve(Z @ Z.T + np.diag(RIDGE / weights), 2. * y - 1.)
    w = (Z.T @ dual) / np.concatenate(scales)
    return w, -float(np.concatenate(means) @ w)


def train(X, y, groups):
    """Find difficult negatives using pilots trained on other groups only."""
    if len(np.unique(groups)) < 2 or len(groups) != len(y):
        raise ValueError("At least two groups are required.")
    pilot = np.empty(len(y))
    for g in np.unique(groups):
        tr = groups != g
        w, b = linear(X[tr], y[tr], np.ones(tr.sum()))
        pilot[~tr] = view_policy.second(X[~tr] @ w + b)
    hard = (y == 0) & (pilot >= 0)
    return linear(X, y, np.where(hard, HARD_WEIGHT, 1.)), hard


def grouped(X, y, folds):
    """Outer validation keeps all views and both classes of an ID together."""
    scores = np.empty(len(y))
    for g in np.unique(folds):
        tr = folds != g
        model, _ = train(X[tr], y[tr], folds[tr])
        scores[~tr] = lab.margin(X[~tr], model)
    return scores


def replay(clip, model):
    review = lab.Review(model=model)
    for i, raw in enumerate(vision._frames(str(clip.path), False, Event())):
        review.step(raw, i)
    features = review.features()
    if not model:
        return features
    event = review.finish()
    return features, review.score, event is not None


def fit(clips, X, y, ids, out):
    if len(y) != 90 or np.any(ids > 45) or any(c.split == "test" for c in clips):
        raise ValueError("Fit on development clips only.")
    folds = (ids - 1) // 9
    (w, b), hard = train(X, y, folds)
    scores = grouped(X, y, folds)
    model = out / lab.MODEL.name
    payload = dict(version=lab.VERSION, training="MNNIT lab IDs 1-45. See NOTICE.md.",
                   ridge=RIDGE, hard_weight=HARD_WEIGHT, bias=b, weights=w.tolist())
    with model.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
    view_policy.table(out/"development.csv", [
        dict(recording=c.name, acted_concealment=c.label, fold=int(f)+1,
             margin=float(s), review_cue=int(s>=0), hard_negative=int(h), video_sha256=digest(c.path))
        for c, f, s, h in zip(clips, folds, scores, hard)])
    stats = dict(development=summarize(y, scores), hard_negatives=int(hard.sum()),
                 model_sha256=digest(model), status="Exploratory selection using 90 development clips.")
    view_policy.save(out/"development.json", stats)
    print(json.dumps(stats))


def audit(clips, X, y, ids, runs, out, path):
    dev, test = ids <= 45, ids > 45
    if dev.sum() != 90 or test.sum() != 89:
        raise ValueError("Expected the original 90/89 allocation.")
    model = lab.load(path)
    refit, _ = train(X[dev], y[dev], (ids[dev]-1)//9)
    for a, b in zip(model, refit):
        np.testing.assert_allclose(a, b, atol=1e-6)
    scores = lab.margin(X, model)
    np.testing.assert_allclose(scores, [r[1] for r in runs], atol=1e-7)
    np.testing.assert_array_equal(scores >= 0, [r[2] for r in runs])
    legacy = X[:, :, :sum(original.LENGTHS)]
    timing = X[:, :, :sum(temporal.LENGTHS)]
    w, b = original.load()
    old = view_policy.second(legacy @ w + b) - original.cutoff()
    previous = temporal.margin(timing, temporal.load())
    view_policy.table(out/"comparison.csv", [
        dict(recording=c.name, acted_concealment=c.label, motion_012_margin=float(o),
             temporal_margin=float(a), ensemble_margin=float(s), review_cue=int(s>=0),
             outcome=("T" if int(s>=0)==c.label else "F")+("P" if s>=0 else "N"),
             video_sha256=digest(c.path))
        for c, o, a, s in zip(clips, old, previous, scores) if c.split == "test"])
    prior, _, folds = train_temporal.grouped(timing, y, ids)
    grouped_scores = grouped(X, y, folds)
    base_metrics = view_policy.nested(legacy, y, ids, clips, out)
    view_policy.table(out/"grouped-ensemble.csv", [
        dict(recording=c.name, acted_concealment=c.label, fold=int(f)+1,
             temporal_margin=float(a), ensemble_margin=float(s), review_cue=int(s>=0))
        for c, f, s, a in zip(clips, folds, grouped_scores, prior)])
    results = dict(comparison=dict(motion_012=summarize(y[test], old[test]),
                                   temporal=summarize(y[test], previous[test]),
                                   ensemble=summarize(y[test], scores[test])),
                   grouped=dict(motion_012=base_metrics, temporal=summarize(y, prior),
                                ensemble=summarize(y, grouped_scores)),
                   model_sha256=digest(path), replayed=len(y), all_decisions_match=True,
                   status="Known lab benchmark. No independent store or destination labels.")
    view_policy.save(out/"audit.json", results)
    print(json.dumps(results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "audit"))
    p.add_argument("lab", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=range(1,9))
    p.add_argument("--model", type=Path, default=lab.MODEL)
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    fitting = args.action == "fit"
    model = () if fitting else lab.load(args.model)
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
