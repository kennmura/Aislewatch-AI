"""Local per-torso, per-hand evidence, with a frozen legacy model for comparison.

No identifiers leave the rolling buffer. A cue is only an inbox review request.
"""
from collections import deque
from dataclasses import dataclass, field
import json
import math

import numpy as np
from . import sequence as seq
from .vision import FPS, W, H

R = W / H
COOLDOWN = 7 * FPS
MAX_AGE = 3 * FPS


@dataclass
class _Track:
    center: tuple
    size: float
    samples: deque = field(default_factory=lambda: deque(maxlen=seq.WINDOW))
    arms: tuple = field(default_factory=lambda: (deque(maxlen=MAX_AGE+1), deque(maxlen=MAX_AGE+1)))


def _inside(p, box):
    x, y, w, h = box
    return x <= p[0] <= x+w and y <= p[1] <= y+h


def _arm_update(arm, point, center, size, hip, zone, bags, tick):
    if point is None:
        arm.clear()
        return None
    # Compare wrist offsets relative to the moving torso, not a walk past a shelf.
    relative = ((point[0]-center[0])/size, (point[1]-center[1])/size)
    reach = math.dist(center, point)/size
    body = min(reach, math.dist(hip, point)/size)
    bag = any(_inside(point, b) for b in bags)
    shelf = _inside(point, zone)
    arm.append((tick, relative, shelf, reach, body, bag))
    baseline = [p for p in arm if p[2] and p[0] < tick and p[3] >= .65]
    if len(baseline) < 2:
        return None
    prior = max(baseline, key=lambda x: math.dist(relative, x[1]))
    shift = math.dist(relative, prior[1])
    if shift < .35 or not (body <= .65 or bag):
        return None
    return (min(shift, 2.), min(prior[3], 2.), min(body, 2.), float(bag),
            (tick-prior[0])/MAX_AGE, float(not shelf))


class Windows:
    """Feed the same causal window generator to evaluation, training and the app."""
    def __init__(self, zone):
        x, y, w, h = zone
        self.zone = zone
        self.bounds = (x*R, y, w*R, h)
        self.tracks = []
        self.last_tick = -1

    def step(self, poses, bags, tick):
        if self.last_tick+1 != tick:
            self.tracks.clear()
        self.last_tick = tick
        options = [[i for i, t in enumerate(self.tracks)
                    if .6 < size/t.size < 1.65 and math.dist(center, t.center) < .68*min(t.size, size)]
                   for center, size, _, _ in poses]
        tracks = []
        proposals = []
        for (center, size, hip, wrists), ids in zip(poses, options):
            if len(ids) == 1 and sum(ids[0] in group for group in options) == 1:
                t = self.tracks[ids[0]]
            else:
                t = _Track(center, size)
            t.center, t.size = center, size
            tracks.append(t)
            # A wrist gap invalidates the current path. Record only same-arm transitions.
            paths = [_arm_update(arm, p, center, size, hip, self.bounds, bags, tick)
                     for arm, p in zip(t.arms, wrists)]
            t.samples.append((seq.sample([(center, size, hip, wrists)], bags, self.zone), paths))
            if (tick+1) % FPS or len(t.samples) < seq.MINIMUM:
                continue
            rows = np.array([s[0] for s in t.samples], dtype=float)
            if rows[:, 0].sum() < 8 or not rows[:, 1].any():
                continue
            # Retain each path until the next scheduled score. Never join opposite hands.
            recent = list(t.samples)[-FPS:]
            for arm in (0, 1):
                valid = [p[arm] for _, p in recent if p[arm] is not None]
                if valid:
                    path = max(valid, key=lambda x: x[0])
                    proposals.append(np.r_[seq.summarize(rows), path, len(valid)/FPS])
        self.tracks = tracks
        return proposals


FEATURES = 87
SCHEMA = "aislewatch.wrist-path.1"


def validate(model):
    if not isinstance(model, dict) or model.get("schema") != SCHEMA:
        raise ValueError("Unexpected wrist path model.")
    for key in ("mean", "scale", "weights"):
        a = np.asarray(model.get(key))
        if a.shape != (FEATURES,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all() or np.max(abs(a)) > 1e5:
            raise ValueError("Invalid model coefficients.")
        if key == "scale" and np.min(a) < .01:
            raise ValueError("Invalid normalization.")
    for key in ("threshold", "bias"):
        if type(model.get(key)) not in (float, int) or not abs(model[key]) <= 1e5:
            raise ValueError("Invalid model parameters.")
    return model


def load(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("Check the local wrist path model file.")
    return validate(json.loads(path.read_text(encoding="utf-8")))


def margin(features, model):
    if model.get("schema") == SCHEMA:
        z = (np.asarray(features)-model["mean"])/model["scale"]
        return float(z @ model["weights"] + model["bias"] - model["threshold"])
    # The distributed legacy head uses the original 80 scene descriptors.
    z = (np.asarray(features)[:80]-model["mean"])/model["scale"]
    return float(.5 + z @ model["weights"] - seq.THRESHOLD)


class Review:
    def __init__(self, zone, model=None):
        self.windows = Windows(zone)
        self.model = validate(model) if model is not None else json.loads(seq.MODEL.read_text())
        self.last = -COOLDOWN

    def observe(self, poses, bags, tick):
        proposals = self.windows.step(poses, bags, tick)
        if tick-self.last < COOLDOWN or not proposals:
            return False
        if max(margin(p, self.model) for p in proposals) < 0:
            return False
        self.last = tick
        return True
