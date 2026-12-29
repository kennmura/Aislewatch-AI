"""Offline retrospective queue ranking. No camera, live alert or enforcement path.

Run from the application directory with python -m tools.queue_study study.
The score command accepts new CSVs with the seven measurement columns in INPUT,
including an opaque, unique recording handle. Only the five derived signals in
FEATURES reach the model. Queue order is for supervised human review only.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "Test-Results"
DATA = ROOT / "Case-Review.csv"
OUT = ROOT / "Queue-Study"
INPUT = ("recording", "rolling_cue", "baseline_motion", "geometric_wrist",
         "interaction_samples", "pose_samples", "bag_samples")
FEATURES = [*INPUT[1:4], "pose_coverage", "any_bag_frame"]
VERSION = "aislewatch-offline-queue-1"
L2 = .05  # penalty on standardized slopes in the mean log-loss objective
CREDIT = ("Mohd. Aquib Ansari and Dushyant Kumar Singh, MNNIT V1 (2023), "
          "https://doi.org/10.17632/r3yjf35hzr.1 via kipshidze mirror V2, "
          "https://creativecommons.org/licenses/by/4.0/. Fitted logistic regression "
          "to aggregate measurements on 89 staged files. See NOTICE.md.")


def measurements(row):
    """Use no scenario labels, file names, event timestamps, row order or raw lengths."""
    cue, motion, wrist, total, poses, bags = [int(row[key]) for key in INPUT[1:]]
    if any(v not in (0, 1) for v in (cue, motion, wrist)):
        raise ValueError("Cue fields must be 0 or 1.")
    if total <= 0 or not 0 <= bags <= poses <= total:
        raise ValueError("Invalid sample counts.")
    return (cue, motion, wrist, poses / total, int(bags > 0))


def load_rows(path, labeled=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        needed = set(INPUT)
        if labeled:
            needed.add("acted_concealment")
        if not needed.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError("Check missing or repeated CSV columns. See INPUT in queue_study.py.")
        rows = list(reader)
    seen = set()
    for row in rows:
        name = row["recording"]
        if not name or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name) or name in seen:
            raise ValueError("Use unique, simple recording handles.")
        seen.add(name)
        measurements(row)
    if not rows:
        raise ValueError("No recordings found.")
    return rows


def folds(rows):
    """Use recording numbers solely for split membership and integrity checks."""
    expected = {f"{label}-{i}" for label, end, excluded in
                [("normal", 90, {51, 52, 56}), ("shoplifting", 93, {49})]
                for i in range(46, end + 1) if i not in excluded}
    if len(rows) != len(expected) or {r["recording"] for r in rows} != expected:
        raise ValueError("The study expects the original 89 distinct comparison cases.")
    numbers = np.array([int(r["recording"].rsplit("-", 1)[1]) for r in rows])
    for lo in range(46, 94, 10):
        hi = min(lo + 9, 93)
        yield f"{lo}-{hi}", (numbers >= lo) & (numbers <= hi)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def fit(x, y):
    if set(y) != {0, 1}:
        raise ValueError("Both classes are required.")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .10)
    z = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    # Equal combined weight for each class. Intercept is unpenalized.
    sw = np.where(y == 1, .5 / y.sum(), .5 / (len(y) - y.sum()))
    reg = np.diag([0.] + [L2] * len(FEATURES))
    w = np.zeros(z.shape[1])
    for _ in range(50):
        p = sigmoid(z @ w)
        grad = z.T @ (sw * (p - y)) + reg @ w
        hess = (z.T * (sw * p * (1 - p))) @ z + reg
        delta = np.linalg.solve(hess, grad)
        w -= delta
        if np.max(np.abs(delta)) < 1e-10:
            break
    else:
        raise ValueError("Fit did not converge.")
    return dict(version=VERSION, features=FEATURES, mean=mean.tolist(),
                scale=scale.tolist(), intercept=float(w[0]), weights=w[1:].tolist(),
                penalty=L2, n=len(x), purpose="Offline review ranking only. No alerts.",
                source=CREDIT)


def scores(x, model):
    if model.get("version") != VERSION or model.get("features") != FEATURES:
        raise ValueError("Unsupported model or feature order.")
    arrays = [np.asarray(model[key], dtype=float) for key in ("mean", "scale", "weights")]
    if any(a.shape != (len(FEATURES),) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Invalid model arrays.")
    mean, scale, weights = arrays
    bias = float(model["intercept"])
    if not np.isfinite(bias) or (scale < .10).any():
        raise ValueError("Invalid model scale or intercept.")
    # The published precision also defines ties for the ranking comparison.
    return sigmoid(((x - mean) / scale) @ weights + bias).round(10)


def intervals(values):
    """Return one-based rank intervals, preserving every tie."""
    start = 1
    result = {}
    for value, count in sorted(Counter(values).items(), reverse=True):
        result[value] = (start, start + count - 1)
        start += count
    return [result[value] for value in values]


def paired(y, values):
    # Compare only pairs scored by the same fit. Count ties as half a win.
    a = values[y == 1, None]
    b = values[y == 0]
    return int((a > b).sum()), int((a == b).sum()), int(a.size * b.size)


def budget(y, values, k):
    """At a tied review cutoff give the attainable range and uniform expectation."""
    low = high = 0
    expected = 0.
    for level in sorted(set(values), reverse=True):
        subset = y[values == level]
        take = min(k, len(subset))
        hits = int(subset.sum())
        low += max(0, take - (len(subset) - hits))
        high += min(hits, take)
        expected += take * hits / len(subset)
        k -= take
        if not k:
            break
    return low, expected, high


def stats(y, values, k):
    # A fixed .50 partition describes scores retrospectively. It is never an alert rule.
    selected = values >= .50
    wins, ties, pairs = paired(y, values)
    lo, expectation, hi = budget(y, values, k)
    return dict(n=len(y), tp=int(y[selected].sum()), fp=int((1-y[selected]).sum()),
                fn=int(y[~selected].sum()), tn=int((1-y[~selected]).sum()),
                paired_wins=wins, paired_ties=ties, pairs=pairs, review_slots=k,
                staged_min=lo, staged_expected=expectation, staged_max=hi)


def summary(block, name, counts):
    tp, fp, fn, tn = [counts[key] for key in ("tp", "fp", "fn", "tn")]
    def ratio(a, b):
        return round(a / b, 6) if b else ""
    return dict(block=block, method=name, **{k: round(v, 6) for k, v in counts.items()},
                accuracy=ratio(tp + tn, counts["n"]), recall=ratio(tp, tp + fn),
                precision=ratio(tp, tp + fp), false_positive_rate=ratio(fp, fp + tn),
                auc_within_blocks=ratio(counts["paired_wins"] + .5 * counts["paired_ties"],
                                        counts["pairs"]))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def diagnostics(x, y):
    groups = defaultdict(Counter)
    for key, label in zip(x, y):
        groups[tuple(key)][int(label)] += 1
    return [dict(zip(FEATURES, key), ordinary=c[0], staged=c[1],
                 mixed=int(bool(c[0] and c[1])), unavoidable_errors=min(c[0], c[1]))
            for key, c in sorted(groups.items())]


def study(path=DATA, out=OUT):
    rows = load_rows(path, labeled=True)
    # Canonicalize the training order without using it as a feature or tiebreak.
    rows.sort(key=lambda row: row["recording"])
    x = np.array([measurements(row) for row in rows])
    y = np.array([int(row["acted_concealment"]) for row in rows])
    if set(y) != {0, 1} or y.sum() != 47:
        raise ValueError("Expected 47 staged cases and 42 ordinary cases.")
    overall = defaultdict(Counter)
    predictions, metrics = [], []
    for name, test in folds(rows):
        model = fit(x[~test], y[~test])
        held = scores(x[test], model)
        baseline = x[test, 0]
        slots = int(baseline.sum())
        for method, values in (("rolling", baseline), ("queue_oof", held)):
            counts = stats(y[test], values, slots)
            overall[method].update(counts)
            metrics.append(summary(name, method, counts))
        for i, value, rank in zip(np.flatnonzero(test), held, intervals(held)):
            predictions.append(dict(recording=rows[i]["recording"], block=name, train_n=model["n"],
                                    acted_concealment=int(y[i]), rolling_cue=int(x[i, 0]),
                                    oof_rank_score=float(value), rank_first=rank[0], rank_last=rank[1]))
    totals = [summary("all", name, counts) for name, counts in overall.items()]
    groups = diagnostics(x, y)
    # This separate future-scoring fit contributes NO predictions to the metrics.
    final = fit(x, y)
    final["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "Comparison.csv", totals + metrics)
    write_csv(out / "Held-Out-Scores.csv", predictions)
    write_csv(out / "Feature-Groups.csv", groups)
    with (out / "queue-model.json").open("x", encoding="utf-8") as stream:
        json.dump(final, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Exploratory, fixed 0.50 score partition. No alerts issued.")
    for row in totals:
        print(row)
    print("Minimum errors for a single deterministic rule on these five features:",
          sum(r["unavoidable_errors"] for r in groups))
    return totals


def score_new(path, model_path, output):
    rows = load_rows(path)
    model = json.loads(model_path.read_text(encoding="utf-8"))
    x = np.array([measurements(row) for row in rows])
    values = scores(x, model)
    queue = [dict(recording=r["recording"], offline_rank_score=float(value),
                  rank_first=rank[0], rank_last=rank[1])
             for r, value, rank in zip(rows, values, intervals(values))]
    # Input order within a tie has no significance. No records are filtered.
    write_csv(output, sorted(queue, key=lambda r: r["rank_first"]))
    print("Offline scores only. All recordings retained. Equal ranks have equal priority.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    train = commands.add_parser("study", help="Rebuild the 89-record exploratory comparison")
    train.add_argument("--input", type=Path, default=DATA)
    train.add_argument("--out", type=Path, default=OUT, help="Use a fresh output directory")
    run = commands.add_parser("score", help="Rank complete, unlabeled recordings offline")
    run.add_argument("input", type=Path)
    run.add_argument("--model", type=Path, default=OUT / "queue-model.json")
    run.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.command == "study":
            study(args.input, args.out)
        else:
            score_new(args.input, args.model, args.out)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
