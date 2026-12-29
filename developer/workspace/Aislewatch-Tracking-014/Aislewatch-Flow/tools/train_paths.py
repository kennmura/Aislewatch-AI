"""Fit a bounded wrist-path or shelf-motion detector on local, explicitly labelled recordings.

No network, live camera, persistent pose trace, customer database or alert path.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import threading

import numpy as np

from edge import behavior, continuity as ct, sequence as seq, shelf_ml, vision

PARTS = ("train", "validation", "test")
COLUMNS = ("clip", "path", "label", "group", "split", "x", "y", "width", "height")
CREDIT = ("Mohd. Aquib Ansari and Dushyant Kumar Singh, MNNIT V1, 2023, "
          "https://doi.org/10.17632/r3yjf35hzr.1 via kipshidze V2. "
          "https://creativecommons.org/licenses/by/4.0/. Extracted wrist windows, "
          "fitted logistic coefficients and selected a threshold. See NOTICE.md.")


@dataclass
class Recording:
    name: str
    path: Path
    label: int
    group: str
    split: str
    area: tuple


@dataclass
class Result:
    name: str
    label: int
    original: list
    guarded: list
    windows: list
    gates: Counter = field(default_factory=Counter)
    original_peak: float | None = None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mnnit(root):
    """Only use IDs 1-45 for development. IDs 46+ match the original comparison."""
    root = root.resolve(strict=True)
    found = {}
    for folder, end, excluded in [("normal", 90, set()), ("shoplifting", 93, {49})]:
        for i in range(1, end+1):
            if i in excluded:
                continue
            path = root/folder/f"{folder}-{i}.mp4"
            if not path.is_file() or not path.resolve().is_relative_to(root):
                raise ValueError("Use the complete mirror, including its original filenames.")
            sha = digest(path)
            if folder == "normal" and i in (51, 52, 56):
                earlier = {51:50, 52:44, 56:55}[i]
                if sha != digest(root/folder/f"normal-{earlier}.mp4"):
                    raise ValueError("Unexpected duplicate layout in mirror.")
                continue
            if sha in found:
                raise ValueError("Unexpected duplicate in the MNNIT archive.")
            split = "test" if i > 45 else "validation" if i > 35 else "train"
            found[sha] = Recording(path.stem, path, int(folder=="shoplifting"),
                                   "id-"+str(i), split, tuple(seq.CALIBRATION))
    if len(found) != 179:
        raise ValueError("Expected 179 distinct files.")
    return list(found.values())


def manifest(path):
    base = path.resolve(strict=True).parent
    seen, files, splits, cases = set(), set(), {}, []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or []) != COLUMNS:
            raise ValueError("Use the template columns in order.")
        for row in rows:
            name, group, split = row["clip"], row["group"], row["split"]
            if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", key)
                   for key in (name, group)) or name in seen:
                raise ValueError("Use unique anonymous clip handles and nonempty group handles.")
            if split not in PARTS or splits.setdefault(group, split) != split:
                raise ValueError("Unknown split or group shared between splits.")
            if row["label"] not in ("0", "1"):
                raise ValueError("Use independently confirmed 0/1 labels only.")
            area = tuple(float(row[key]) for key in COLUMNS[-4:])
            vision._zone(area)
            x, y, w, h = area
            if min(w,h)<.05 or x+w>1.0000001 or y+h>1.0000001:
                raise ValueError("Use a shelf zone supported by the app, at least 5% per side.")
            if area == (0., 0., 1., 1.):
                raise ValueError("Select a smaller shelf area.")
            source = (base/row["path"]).resolve(strict=True)
            if not source.is_relative_to(base) or not source.is_file() or source.suffix.lower() not in (".mp4", ".mkv", ".avi", ".mov", ".webm"):
                raise ValueError("Use video files under the manifest directory.")
            sha = digest(source)
            if sha in files:
                raise ValueError("Duplicate recording detected.")
            seen.add(name)
            files.add(sha)
            cases.append(Recording(name, source, int(row["label"]), group, split, area))
    for part in PARTS:
        counts = Counter(c.label for c in cases if c.split==part)
        if min(counts[0], counts[1]) < (5 if part=="train" else 2):
            raise ValueError("Each split needs both labels, at least 5 each for train and 2 each for validation/test.")
    return cases


def extract_motion(case):
    stream = vision._frames(str(case.path.resolve()), False, threading.Event())
    detector = shelf_ml.Windows(case.area)
    simple = vision.Detector(case.area, 50)
    result = Result(case.name, case.label, [], [], [])
    try:
        for tick, raw in enumerate(stream):
            if simple.step(vision._pixels(raw), tick):
                result.original.append(tick)
            candidates = detector.step(raw, tick)
            if candidates:
                result.windows.append((tick, np.stack(candidates)))
        if simple.finish():
            result.original.append(tick)
    finally:
        stream.close()
    return result


def extract(case, models):
    stream = vision._frames(str(case.path.resolve()), False, threading.Event())
    original = seq.Sequence(case.area)
    path = ct.Windows(case.area)
    legacy = json.loads(seq.MODEL.read_text())
    result = Result(case.name, case.label, [], [], [])
    try:
        for tick, raw in enumerate(stream):
            poses, bags = models.observe(raw)
            if original.observe(poses, bags, tick):
                result.original.append(tick)
            # Count every scheduled opportunity, including ones in cooldown.
            # Keep missing observations separate from low scores.
            if (tick+1)%vision.FPS==0 and len(original.rows)>=seq.MINIMUM:
                if sum(r[0] for r in original.rows)<8:
                    result.gates["few_wrist_frames"] += 1
                elif not any(r[1] for r in original.rows):
                    result.gates["outside_zone"] += 1
                else:
                    result.gates["scored"] += 1
                    value = seq.score(original.rows, legacy)
                    if result.original_peak is None or value > result.original_peak:
                        result.original_peak = value
            candidates = path.step(poses, bags, tick)
            if candidates:
                result.windows.append((tick, np.stack(candidates)))
                if (not result.guarded or tick-result.guarded[-1] >= ct.COOLDOWN) and any(
                        ct.margin(f, legacy) >= 0 for f in candidates):
                    result.guarded.append(tick)
    finally:
        stream.close()
    return result


def _fit_logit(x, y, weights):
    # Newton updates on clip-weighted logistic loss, fixed L2 on the slopes.
    z = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(z.shape[1])
    reg = np.diag([1e-6]+[.10]*x.shape[1])
    for _ in range(40):
        prob = 1/(1+np.exp(-np.clip(z @ w, -35, 35)))
        grad = z.T @ (weights*(prob-y))+reg @ w
        hess = (z.T*(weights*prob*(1-prob))) @ z+reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            return w
    raise ValueError("Optimizer did not converge. Check feature quality.")


def fit(train, backend=ct):
    # Multiple-instance learning. A positive label describes the recording, not
    # every gesture. Alternate fitting and selection of a likely positive window.
    bags = [(r.label, np.concatenate([x for _, x in r.windows])) for r in train if r.windows]
    counts = Counter(y for y, _ in bags)
    if min(counts[0], counts[1]) < 3:
        raise ValueError("Need at least three training recordings with eligible paths per class. Inspect camera coverage and zones.")
    x = np.concatenate([samples for _, samples in bags])
    mass = np.concatenate([np.full(len(samples), .5/counts[y]/len(samples))
                           for y, samples in bags])
    mu = mass @ x
    scale = np.sqrt(mass @ ((x-mu)**2)).clip(.075, None)
    norm = [(y, (samples-mu)/scale) for y, samples in bags]
    w = np.zeros(backend.FEATURES+1)
    for epoch in range(5):
        xs, ys, ws = [], [], []
        for label, samples in norm:
            if epoch and label:
                # Split weight over all tied maxima. Never break ties by recording ID.
                scores = samples @ w[1:]
                samples = samples[scores >= scores.max()-1e-10]
            xs.append(samples)
            ys.extend([label]*len(samples))
            ws.extend([.5/counts[label]/len(samples)]*len(samples))
        w = _fit_logit(np.concatenate(xs), np.asarray(ys), np.asarray(ws))
    return backend.validate(dict(schema=backend.SCHEMA, mean=mu.tolist(), scale=scale.tolist(),
                            weights=w[1:].tolist(), bias=float(w[0]), threshold=0.,
                            train_clips=len(train), eligible_train_clips=len(bags)))


def algorithm(model):
    return shelf_ml if model["schema"] == shelf_ml.SCHEMA else ct


def peak(r, model):
    return max((algorithm(model).margin(a, model)+model["threshold"] for _, x in r.windows for a in x),
               default=-math.inf)


def classify(r, model):
    hits = []
    for tick, x in r.windows:
        if hits and tick-hits[-1] < algorithm(model).COOLDOWN:
            continue
        if max(algorithm(model).margin(a, model) for a in x) >= 0:
            hits.append(tick)
    return hits


def choose(validation, model):
    # Fix the budget in advance for both detectors. The legacy head already
    # saw the original validation IDs and cannot define a fair new threshold.
    allowed = sum(not r.label for r in validation)//10
    scores = [(peak(r, model), r.label) for r in validation]
    finite = sorted({s for s, _ in scores if math.isfinite(s)})
    if not finite:
        raise ValueError("No usable validation paths.")
    best = None
    for threshold in finite:
        tp = sum(y for s, y in scores if s >= threshold)
        fp = sum(1-y for s, y in scores if s >= threshold)
        if fp <= allowed and tp > 0:
            best = max(best or (0, 0, 0), (tp, -fp, threshold))
    if not best:
        raise ValueError("No useful validation threshold matches the false-positive budget. No model exported.")
    model["threshold"] = float(best[-1])
    model["validation_clips"] = len(validation)
    model["validation_fp_budget"] = allowed
    return algorithm(model).validate(model)


def evaluate(part, records, model, backend=ct):
    details, totals = [], []
    methods = ["original", "wrist_path"] + (["wrist_fit"] if model else [])
    if backend is shelf_ml:
        methods = ["motion_baseline"] + (["shelf_ml"] if model else [])
    for r in records:
        outputs = [r.original]+([] if backend is shelf_ml else [r.guarded])+([classify(r, model)] if model else [])
        line = dict(split=part, clip=r.name, label=r.label, candidate_times=len(r.windows))
        if backend is ct:
            line.update(few_wrist_frames=r.gates["few_wrist_frames"], outside_zone=r.gates["outside_zone"],
                        original_scored=r.gates["scored"], original_peak=r.original_peak,
                        original_miss_reason=("triggered" if r.original else "below_threshold" if r.gates["scored"]
                            else "no_zone_overlap" if r.gates["outside_zone"] else "too_few_wrist_frames"
                            if r.gates["few_wrist_frames"] else "too_short"))
        if model:
            line["fitted_peak_margin"] = peak(r, model)-model["threshold"] if r.windows else None
            line["fitted_result"] = ("triggered" if outputs[-1] else "below_threshold" if r.windows else "no_eligible_window")
        for method, ticks in zip(methods, outputs):
            line[method] = int(bool(ticks))
            line[method+"_s"] = " ".join(str(t/vision.FPS) for t in ticks)
        details.append(line)
    for method in methods:
        c = Counter((row["label"], row[method]) for row in details)
        tp, fp, fn, tn = c[1,1], c[0,1], c[1,0], c[0,0]
        totals.append(dict(split=part, method=method, clips=len(records), tp=tp, fp=fp, fn=fn, tn=tn,
            accuracy=(tp+tn)/len(records), recall=tp/(tp+fn), precision=tp/(tp+fp) if tp+fp else "",
            false_positive_rate=fp/(fp+tn), missed_without_path=sum(
            row["label"] and not row["candidate_times"] for row in details) if method not in ("original","motion_baseline") else ""))
    return details, totals


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(cases, engine, out, credit, backend=ct):
    out.mkdir(parents=True, exist_ok=False)
    parts = {}
    def process(part):
        rows = [case for case in cases if case.split==part]
        parts[part] = []
        for i, case in enumerate(rows):
            parts[part].append(extract_motion(case) if backend is shelf_ml else extract(case, engine))
            if (i+1)%10 == 0 or i+1==len(rows):
                print(f"{part} {i+1}/{len(rows)}", flush=True)
    process("train")
    process("validation")
    try:
        model = choose(parts["validation"], fit(parts["train"], backend))
    except ValueError as err:
        print(str(err), "Reporting baselines only.")
        model = None
    # Evaluate all held-out recordings only after freezing the model.
    process("test")
    detail, totals = [], []
    for part in ("validation", "test"):
        d, m = evaluate(part, parts[part], model, backend)
        detail.extend(d)
        totals.extend(m)
    write_csv(out/"per-clip.csv", detail)
    write_csv(out/"metrics.csv", totals)
    if model:
        model["source"] = credit
        filename = "shelf-ml.json" if backend is shelf_ml else "wrist-fit.json"
        with (out/filename).open("x", encoding="utf-8") as f:
            json.dump(model, f, indent=2, allow_nan=False)
    for row in totals:
        print(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--mnnit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--motion-only", action="store_true", help="No MediaPipe required. Learn from shelf changes.")
    p.add_argument("--models", type=Path, default=behavior.folder())
    a = p.parse_args()
    data = mnnit(a.mnnit) if a.mnnit else manifest(a.manifest)
    if a.motion_only:
        return run(data, None, a.out, CREDIT.replace("wrist windows", "shelf-motion features")
                   if a.mnnit else "Local motion fit. Retain source attribution separately.", shelf_ml)
    engine = behavior.Models(a.models.resolve())
    try:
        run(data, engine, a.out, CREDIT if a.mnnit else "Local fit. Retain source attribution separately.")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
