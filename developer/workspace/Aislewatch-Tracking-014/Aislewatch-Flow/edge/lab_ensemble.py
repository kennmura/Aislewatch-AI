"""Five-view ensemble for manual review of short staged lab recordings.

No identities, raw appearance, clip lengths or file metadata enter the
classifier. A motion cue never establishes item placement or payment.
"""
import json
from pathlib import Path

import numpy as np

from . import interaction_ml as motion, temporal, vision

MODEL = Path(__file__).with_name("lab-ensemble.json")
VERSION = "lab-ensemble-1"
LENGTHS = temporal.LENGTHS + (440, 272, 240)
REGIONS = motion.REGIONS + ((4, 7, 4, 9), (5, 7, 6, 9), (3, 6, 3, 6),
                            (6, 9, 4, 7), (3, 6, 7, 10))


def describe(tiles):
    """Measure directional contrasts and isolate activity at the counter."""
    base = temporal.describe(tiles)
    regions = np.stack([tiles[:, :, y0:y1, x0:x1].mean((2, 3))
                        for x0, x1, y0, y1 in REGIONS], axis=1)
    amount = regions[:, :, [0, 1, 2, 4]].mean(2)
    background = amount[:, [1, 2]].mean(1, keepdims=True)
    counter = amount[:, [3, 7]].mean(1, keepdims=True)
    stable = np.exp(-7 * background)
    quiet = stable * np.exp(-5 * counter)
    following = temporal.previous(counter[::-1])[::-1]
    local = regions[:, [0, 4, 6, 8, 9, 10, 12, 13, 14, 15, 16], :10]
    preceding = motion.statistics(local * (quiet * following)[:, :, None])

    # Opposing directions can cancel in an average. Retain both tails.
    right, left, down, up = regions[:, :, 6:10].transpose(2, 0, 1)
    delta = np.stack([right-left, up-down, right+left-up-down,
                      regions[:, :, 1]-regions[:, :, 0]], 2) * stable[:, :, None]
    ranked = np.sort(delta, axis=0)
    contrast = np.stack([delta.mean(0), delta.std(0), ranked[:4].mean(0),
                         ranked[-4:].mean(0)]).ravel()

    # Downweight entering and leaving at the edges of short staged clips.
    window = np.sin(np.pi * np.linspace(0, 1, len(tiles)))[:, None, None]
    middle = motion.statistics(local[:, :6] * window)
    return base + (preceding, contrast, middle)


def views(tiles):
    a = np.asarray(tiles)
    if a.ndim != 4 or a.shape[1:] != (14, 11, 12) or not len(a):
        raise vision.VisionError("Use a 4 to 24 second lab recording.")
    padded = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    return np.stack([np.concatenate(describe(padded[:, :, 1+dy:12+dy, 1+dx:13+dx]))
                     for dx, dy in motion.SHIFTS])


def load(path=MODEL):
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    weights = np.asarray(content["weights"], dtype=np.float64)
    bias = float(content["bias"])
    if (content["version"] != VERSION or weights.shape != (sum(LENGTHS),)
            or not np.isfinite(weights).all() or not np.isfinite(bias)):
        raise ValueError("Invalid lab ensemble model.")
    return weights, bias


def margin(features, model):
    if features.shape[-2:] != (len(motion.SHIFTS), sum(LENGTHS)):
        raise ValueError("Expected five views per clip.")
    weights, bias = model
    scores = features @ weights + bias
    if not np.isfinite(scores).all():
        raise ValueError("Invalid lab scores.")
    return .5 * (scores[..., 0] + scores.mean(axis=-1))


class Review(motion.Review):
    """Bounded 5 Hz sampler, one decision at end of clip."""
    def __init__(self, model=None):
        super().__init__(model=load() if model is None else model, original=True)

    def features(self):
        if self.blocks is None:
            self.previous = None
            self.blocks = views(self.tiles)
        return self.blocks

    def finish(self):
        self.score = float(margin(self.features(), self.model))
        if self.score < 0:
            return None
        return dict(kind="interaction_ml", offset=len(self.tiles) / vision.FPS, features=None,
                    reason="Lab motion cue. Review the full clip for a pickup and where the "
                           "item went. The timestamp marks the end of analysis.")
