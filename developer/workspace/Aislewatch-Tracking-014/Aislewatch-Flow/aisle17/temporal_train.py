"""T17-1. Fit from restricted training-only crops and generated contact pairs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys
import json
import platform
import time
import numpy as np
import cv2 as cv
from sklearn.ensemble import ExtraTreesClassifier
from sklearn import __version__ as sklearn_version

from tools.pilot_train import HERE, real_crops, pattern
from edge.pilot_features import export, infer
from .temporal import texture, features, operating_metrics

families = {"training":list(range(1701, 1711)), "validation":[1711, 1712, 1713],
            "calibration":[1714, 1715, 1716]}


def operating_point(truth, scores):
    if set(truth) != {0, 1}:
        raise ValueError("Both classes required for calibration")
    scores = scores.astype(float)
    candidates = sorted(set([0., *scores, np.nextafter(1., 2.)]))
    allowed = [c for c in candidates if (scores[truth == 0] >= c).mean() < .05]
    return max(allowed, key=lambda c: ((scores[truth == 1] >= c).mean(),
                                      -(scores[truth == 0] >= c).mean(), -c))


def _patch(rng, arm, bg, product):
    img = np.full((40, 40, 3), bg, np.uint8)
    tint = tuple(map(int, arm))
    cv.ellipse(img, (20, 22), (int(rng.integers(11, 24)), 21), 0, 0, 360, tint, -1)
    for i in range(4):
        x = i*6+9
        cv.line(img, (x, 10), (x+1, 22), tuple(map(int, arm*.89)), 1)
    if product is not None:
        w, h = rng.integers(19, 42, 2)
        x, y = map(int, (rng.integers(-4, 9), rng.integers(-5, 6)))
        x, y = max(0, x), max(0, y)
        w, h = min(40-x, w), min(40-y, h)
        img[y:y+h, x:x+w] = cv.resize(product, (w, h))
        if rng.random() < .5:
            cv.ellipse(img, (5, 22), (7, 13), 12, 0, 360, tint, -1)
    mixed = img.astype(float)*rng.uniform(.75, 1.14)+rng.normal(0, rng.uniform(2, 15), img.shape)
    return cv.GaussianBlur(np.clip(mixed, 0, 255).astype(np.uint8), (5, 5), rng.uniform(.4, 1.8))


def make(split, real=()):
    if split != "training" and real:
        raise ValueError("No local training crops outside the training split")
    x, y = [], []
    for family in families[split]:
        rng = np.random.default_rng(family)
        for sample in range(200):
            # Positive removal, empty, already-held and reverse return.
            category = sample % 4
            arm = rng.integers(45, 222, 3).astype(float)
            if rng.random() < .8:
                arm = np.sort(arm)
            base = rng.uniform(50, 184)
            bg = np.clip(base + rng.normal(0, 20, 3), 0, 255)
            if real and rng.random() < .55:
                product = real[int(rng.integers(len(real)))]
            else:
                product = pattern(rng, 1, family)
            patches = []
            for held in (category in {2, 3}, category in {0, 2}):
                patches.append([texture(_patch(rng, arm, bg, product if held else None))
                                for _ in range(rng.integers(2, 6))])
            if rng.random() < .16:
                patches[0] = []
            stock = rng.uniform(.0, .13)
            if category in (0, 3) and rng.random() < .4:
                stock = rng.uniform(.09, .6)
            x.append(features(*patches, stock))
            y.append(int(category == 0))
    return np.array(x, np.float32), np.array(y)


def train(archive, out):
    started = time.perf_counter()
    cv.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    plan = json.loads((HERE/"pilot_plan.json").read_text())
    if len(set(sum(families.values(), []))) != sum(map(len, families.values())):
        raise ValueError("Overlapping generation families")
    with TemporaryDirectory() as td:
        chips = real_crops(archive, plan, Path(td))
    goods = [c for k,c,_,_ in chips if k == 1]
    train_x, train_y = make("training", goods)
    val_x, val_y = make("validation")
    cal_x, cal_y = make("calibration")
    report = dict(families=families, seed=1781, training_rows=len(train_y),
                  validation_rows=len(val_y), calibration_rows=len(cal_y),
                  scope="generated development only, no real performance estimate",
                  real_product_crops=len(goods), archive=plan["real"]["archive_sha256"],
                  sources=sorted(set(k for j,_,k,_ in chips if j == 1)),
                  environment=[platform.python_version(), np.__version__, cv.__version__, sklearn_version])
    bank = {}
    for key, columns in [("outgoing", np.arange((train_x.shape[1]-2)//3)),
                          ("temporal", np.arange(train_x.shape[1]))]:
        model = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=4, max_depth=10,
                                     class_weight="balanced", random_state=1781,
                                     n_jobs=1).fit(train_x[:,columns], train_y)
        export(model, key, bank)
        p = infer(bank[key], val_x[:,columns])[:,1]
        if np.max(abs(model.predict_proba(val_x[:,columns])[:,1]-p)) > 1e-4:
            raise ValueError("Inference export drift")
        bank[key+"_columns"] = columns
        q = infer(bank[key], cal_x[:,columns])[:,1]
        cutoff = operating_point(cal_y, q)
        bank[key+"_cutoff"] = np.array(cutoff, np.float64)
        report[key] = {"precalibration_validation":operating_metrics(val_y, p >= .5),
                       "calibration":operating_metrics(cal_y, q >= cutoff),
                       "cutoff":cutoff}
    np.savez_compressed(out/"weights.npz", **bank)
    report["model_sha256"] = sha256((out/"weights.npz").read_bytes()).hexdigest()
    report["seconds"] = time.perf_counter()-started
    (out/"fit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]))
