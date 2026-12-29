"""Optional short-clip review in the MNNIT lab framing (5 Hz, 4–24 s).

The classifier compares motion in adjacent regions over time. A cue requests
manual review. It cannot identify a product, its destination or a payment.
"""
import json
from pathlib import Path
import numpy as np
from . import interaction_ml as motion, vision

MODEL = Path(__file__).with_name("temporal-model.json")
VERSION = "lab-temporal-1"
LENGTHS = motion.LENGTHS + (36, 36, 36, 36, 36)
LAG = 8  # eight 5 Hz observations cover 1.6 seconds


def previous(values):
    """Past counter activity only, with no wraparound from the end."""
    total = np.zeros_like(values)
    for lag in range(1, LAG + 1):
        total[lag:] += values[:-lag] / LAG
    return total


def describe(tiles):
    """Pair local movement with earlier and later activity at the counter."""
    basic = motion.describe(tiles)
    regions = np.stack([tiles[:, :, y0:y1, x0:x1].mean((2, 3))
                        for x0, x1, y0, y1 in motion.REGIONS], axis=1)
    # Optical flow, luma/chroma changes and differential motion.
    amount = regions[:, :, [0, 1, 2, 4]].mean(2)
    local = amount[:, [6, 9, 4, 8, 0, 10, 5, 3, 7]]
    background = amount[:, [2, 1]].mean(1, keepdims=True)
    counter = amount[:, [3, 7]].mean(1, keepdims=True)
    before = previous(counter)
    after = previous(counter[::-1])[::-1]
    # Suppress activity covering the whole body or the whole counter.
    still = np.exp(-8 * background)
    quiet = np.exp(-8 * amount[:, [3]])
    paired = (local * still * after,
              local * (still * quiet),
              local / (.03 + background) * after,
              local / (.025 + background) * (still * (before + after)),
              local * still * quiet * np.sqrt(before * after))
    return basic + tuple(motion.statistics(a) for a in paired)


def views(tiles):
    a = np.asarray(tiles)
    if a.ndim != 4:
        raise vision.VisionError("Use a 4 to 24 second lab recording.")
    padded = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    return np.stack([np.concatenate(describe(padded[:, :, 1+dy:12+dy, 1+dx:13+dx]))
                     for dx, dy in motion.SHIFTS])


def load(path=MODEL):
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    w = np.asarray(content["weights"], dtype=np.float64)
    bias, cutoff = float(content["bias"]), float(content["cutoff"])
    if (content["version"] != VERSION or w.shape != (sum(LENGTHS),)
            or not np.isfinite(w).all() or not np.isfinite([bias, cutoff]).all()):
        raise ValueError("Invalid temporal model.")
    return w, bias, cutoff


def pooled(scores):
    """The center score and a two-view vote get equal weight."""
    if scores.shape[-1] != len(motion.SHIFTS) or not np.isfinite(scores).all():
        raise ValueError("Expected five finite scores per clip.")
    return .5 * (scores[..., 0] + np.sort(scores, axis=-1)[..., -2])


def margin(X, model):
    weights, bias, cutoff = model
    return pooled(X @ weights + bias) - cutoff


class Review(motion.Review):
    """Same bounded sampler as the original lab review, with a separate model."""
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
                    reason="Temporal lab motion. Review the full clip to check the pickup "
                           "and destination. The timestamp marks the end of analysis.")
