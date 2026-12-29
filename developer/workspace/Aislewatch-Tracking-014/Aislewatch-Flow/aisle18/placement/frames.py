"""Local per-frame adapter. Caller must supply independently observed products."""
from dataclasses import dataclass
from itertools import islice
import numpy as np
from . import Tracker, Observation, describe, contact, _box, _number


@dataclass(frozen=True)
class Detection:
    """Product box with contact state per relevant hand, never upstream IDs."""
    box: tuple
    confidence: float
    contacts: tuple
    source: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "box", _box(self.box))
        object.__setattr__(self, "confidence", _number(self.confidence))
        if not 0 <= self.confidence <= 1:
            raise ValueError("Expected a product confidence in [0,1]")
        object.__setattr__(self, "contacts", _limited(self.contacts, 16))
        contact(self.contacts)


def _limited(rows, limit=64):
    values = tuple(islice(rows, limit+1))
    if len(values)>limit:
        raise OverflowError("Frame budget exceeded")
    return values


class ProductFrames:
    """Own one instance per calibrated camera, recording and uninterrupted scene."""
    def __init__(self, zones):
        self._tracker = Tracker(_limited(zones))
        self._shape = None
        self._stopped = False
        self._unknown = 0

    def step(self, t, bgr, products, *, mobile, blocked, stop=None, cut=False):
        """Unknown coverage (None) withholds placements. An empty tuple means seen clear."""
        if self._stopped:
            raise RuntimeError("Start a fresh session")
        try:
            if cut is not False:
                raise ValueError("Scene changed")
            if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
                    bgr.ndim != 3 or bgr.shape[2] != 3 or
                    not 4 <= bgr.shape[0] <= 2160 or not 4 <= bgr.shape[1] <= 4096):
                raise ValueError("Expected a bounded uint8 BGR frame")
            if self._shape is not None and self._shape != bgr.shape:
                raise ValueError("Camera geometry changed")
            self._shape = bgr.shape
            if blocked is None or mobile is None:
                self._unknown += 1
                blocked = ((0.,0.,1.,1.),)
                if mobile is None:
                    mobile = ()
            observations = []
            for product in _limited(products):
                if stop is not None and stop.is_set():
                    raise InterruptedError("Cancelled")
                if not isinstance(product, Detection):
                    raise ValueError("Expected visible product detections")
                observations.append(Observation(
                    product.box, describe(bgr, product.box), product.confidence,
                    contact(product.contacts), product.source))
            if stop is not None and stop.is_set():
                raise InterruptedError("Cancelled")
            self._tracker.step(t, observations, _limited(mobile), blocked=_limited(blocked))
        except Exception:
            # Incremental recovery after an invalid frame could hide a gap.
            self._stopped = True
            raise

    def result(self):
        return dict(self._tracker.result(), invalid_session=self._stopped,
                    unknown_coverage_frames=self._unknown)
