"""Camera-local motion descriptors. Bounded computation without a pose runtime."""
from collections import deque
import json
import numpy as np

from . import vision as v

SCHEMA = "aislewatch.shelf-motion.1"
WINDOW = 4*v.FPS
CELLS = 6*4
FEATURES = CELLS*5 + 8
COOLDOWN = 7*v.FPS


def validate(model):
    if not isinstance(model, dict) or model.get("schema") != SCHEMA:
        raise ValueError("Unexpected shelf-motion model.")
    for k in ("weights", "scale", "mean"):
        a = np.asarray(model.get(k))
        if (a.shape != (FEATURES,) or a.dtype.kind not in "fiu" or
                not np.isfinite(a).all() or np.max(abs(a)) > 1e5):
            raise ValueError("Invalid model array.")
        if k == "scale" and np.min(a) < .01:
            raise ValueError("Invalid model scale.")
    for k in ("threshold", "bias"):
        if type(model.get(k)) not in (float, int) or not abs(model[k]) <= 1e5:
            raise ValueError("Invalid model parameter.")
    return model


def load(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("Check the shelf-motion model file.")
    return validate(json.loads(path.read_text(encoding="utf-8")))


def margin(x, model):
    z = (x-model["mean"])/model["scale"]
    return float(z @ model["weights"] + model["bias"] - model["threshold"])


class Windows:
    """Capture only changes, never faces, absolute colors, identifiers or names."""
    def __init__(self, zone):
        self.zone = v._zone(zone)
        x, y, w, h = zone
        # Six columns include two adjacent context bands. Accumulate true
        # visible pixels only, never sample outside the image by wrapping.
        yy, xx = np.indices((90, 160))
        cx = np.floor((((xx+.5)/160-x)/w)*4+1).astype(int)
        cy = np.floor((((yy+.5)/90-y)/h)*4).astype(int)
        self.mask = (cx >= 0) & (cx < 6) & (cy >= 0) & (cy < 4)
        self.cell = (cy*6+cx)[self.mask]
        self.den = np.bincount(self.cell, minlength=CELLS).clip(1)
        self.frames = deque(maxlen=WINDOW)
        self.motion = deque(maxlen=WINDOW-1)
        self.last_tick = -1

    def reduce(self, diff):
        values = np.clip((diff[self.mask]-8.)/40., 0., 1.)
        return np.bincount(self.cell, weights=values, minlength=CELLS)/self.den

    def step(self, raw, tick):
        frame = v._pixels(raw)
        if tick != self.last_tick+1:
            self.frames.clear()
            self.motion.clear()
        self.last_tick = tick
        if self.frames:
            diff = v.Detector._change(frame, self.frames[-1])
            if (diff > 25).mean() > .5:
                self.frames.clear()
                self.motion.clear()
            else:
                self.motion.append(self.reduce(diff))
        self.frames.append(frame)
        if len(self.frames) < WINDOW or (tick+1)%v.FPS:
            return []
        motion = np.stack(self.motion)
        shelf = motion.reshape(-1, 4, 6)[:, :, 1:5]
        if np.count_nonzero(shelf.max(axis=(1, 2)) >= .025) < 2:
            return []
        # Early/late motion plus persistent local changes, after exposure correction.
        residual = self.reduce(v.Detector._change(
            np.mean(list(self.frames)[-3:], axis=0), np.mean(list(self.frames)[:3], axis=0)))
        cells = motion.reshape(-1, 4, 6)
        traces = [shelf.mean((1, 2)), cells[:, :, (0, 5)].mean((1, 2)),
                  shelf[:, :2, :].mean((1, 2)), shelf[:, 2:, :].mean((1, 2))]
        dynamics = [a.max() for a in traces] + [np.abs(np.diff(a)).mean() for a in traces]
        return [np.concatenate([motion[:9].mean(0), motion[9:].mean(0),
                    motion.max(0), motion.std(0), residual, dynamics])]


class Review:
    def __init__(self, zone, model):
        self.windows = Windows(zone)
        self.model = validate(model)
        self.last = -COOLDOWN

    def step(self, raw, tick):
        xs = self.windows.step(raw, tick)
        if tick-self.last < COOLDOWN or not xs or margin(xs[0], self.model) < 0:
            return None
        self.last = tick
        return dict(kind="shelf_pattern", offset=tick/v.FPS, features=None,
                    reason="Local motion model matched a four-second pattern near the shelf. Check the video for ordinary activity, obstructions or camera changes.")

    def finish(self):
        return None
