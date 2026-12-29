"""Conservative placement proposals from one initialized merchandise track.

All boxes use original-frame normalized (left, top, right, bottom) coordinates.
Register only monitored shelves and approved shopping basket / cart INTERIORS.
There is no staff alert channel here. Absence, a clip ending or a low score
cannot close an episode. A visible shelf return ends it. Create another
instance for a fresh pickup from that shelf.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def _box(value):
    left, top, right, bottom = map(_number, value)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Invalid normalized rectangle")
    return left, top, right, bottom


def _key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty ID")
    return value


@dataclass(frozen=True)
class Zone:
    id: str
    kind: str
    box: tuple

    def __post_init__(self):
        _key(self.id)
        if self.kind not in ("shelf", "basket", "cart"):
            raise ValueError("Only shelves and approved basket/cart interiors are eligible")
        object.__setattr__(self, "box", _box(self.box))


def _index(zones):
    result = {}
    for z in zones:
        if not isinstance(z, Zone) or z.id in result:
            raise ValueError("Expected unique calibrated zones")
        result[z.id] = z
    return result


def _geometry(box):
    l, t, r, b = box
    return (l + r) / 2, (t + b) / 2, r - l, b - t


def _inside(box, zone):
    l, t, r, b = box
    a, c, d, e = zone.box
    return max(0., min(r, d) - max(l, a)) * max(0., min(b, e) - max(t, c)) / ((r - l) * (b - t))


def _relative(box, zone):
    """Use the shopping container as the reference frame, including zoom."""
    x, y, w, h = _geometry(box)
    if zone.kind == "shelf":
        return x, y, w, h
    l, t, r, b = zone.box
    return (x - l) / (r - l), (y - t) / (b - t), w / (r - l), h / (b - t)


def _distance(anchor, current):
    x, y, w, h = anchor
    return hypot((current[0] - x) / w, (current[1] - y) / h)


def _scale(anchor, current):
    return max(max(a / b, b / a) for a, b in zip(anchor[2:], current[2:]))


@dataclass
class _Rest:
    zone: Zone
    start: float
    box: tuple
    anchor: tuple
    confidence: float
    frames: int = 1


class Placement:
    """Feed observations for a single product, starting at the source or in hand.

    The upstream tracker owns identity association. Supply conflict=True for
    competing assignments. A relink must represent a verified unique match,
    never a reused ID or an interpolated box. For mobile containers provide
    the full list of currently visible containers on each update via zones.
    Fixed shelves are always included. To use only static zones omit zones.
    """
    MIN_CONFIDENCE = .50
    MAX_INTERVAL = .35
    MAX_RELINK = .70
    DEPARTURE = .65
    REST_RADIUS = .35
    REST_TIME = .40
    REST_FRAMES = 3

    def __init__(self, item_id, zones, source=None):
        self.item_id = _key(item_id)
        self.source = source
        self._calibrated = _index(zones)
        self._mobile = False
        self._time = self._seen = None
        self._origin = self._last = None
        self._hand = None
        self._departing = 0
        self._carried = False
        self._outside = set()
        self._rest = self._closed = None
        self._lost = False
        self._withdrawals = 0
        self._reason = "Waiting for a visible product."

    def _zones(self, updates):
        if updates is None and not self._mobile:
            return self._calibrated
        current = {k: z for k, z in self._calibrated.items() if z.kind == "shelf"}
        for key, z in _index(() if updates is None else updates).items():
            registered = self._calibrated.get(key)
            if not registered or registered.kind != z.kind or (z.kind == "shelf" and z != registered):
                raise ValueError("Unknown zone or changed shelf calibration")
            current[key] = z
        self._mobile = True
        return current

    def _event(self, kind, t, box, confidence, reason, destination=None, frames=0):
        return dict(item_id=self.item_id, source=self.source, kind=kind,
                    destination=destination, seconds=t,
                    box=None if box is None else list(box), confidence=confidence,
                    confirmed_at=self._time if kind != "unresolved" else None,
                    stable_frames=frames, reason=reason, verified=False, alert=False)

    def result(self):
        """Return an independent, JSON-serializable snapshot without consuming it."""
        if self._closed:
            return dict(self._closed, box=list(self._closed["box"]))
        return self._event("unresolved", self._seen, self._last, 0., self._reason)

    def _interrupt(self):
        self._hand = self._rest = None
        self._withdrawals = self._departing = 0
        self._outside.clear()

    def update(self, t, item_id, box, confidence, *, observed=True, hand=None,
               release=False, conflict=False, relink=False, zones=None):
        """Return any new proposals or reopen events, never repeated snapshots.

        hand=True means visible contact with this product. False is visible
        non-contact and None is unknown. A direct release=True observation
        independently attests to visible hand separation at the given box.
        Motion alone can establish departure from the seed, never release.
        """
        if item_id != self.item_id:
            return []
        t, confidence = _number(t), _number(confidence)
        if t < 0 or (self._time is not None and t <= self._time):
            raise ValueError("Expected increasing nonnegative timestamps per product")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must lie in [0,1]")
        if any(type(v) is not bool for v in (observed, conflict, relink, release)) or (
                hand is not None and type(hand) is not bool):
            raise ValueError("Evidence flags must be explicit booleans or hand=None")
        valid = observed and not conflict and confidence >= self.MIN_CONFIDENCE
        if valid:
            box = _box(box)
        current = self._zones(zones)
        self._time = t
        if self._closed and self._closed["kind"] == "shelf":
            return []
        if not valid:
            self._interrupt()
            self._lost = self._seen is not None
            self._reason = "Item hidden, identity disputed or confidence too low."
            return []

        geom = _geometry(box)
        interval = 0. if self._seen is None else t - self._seen
        if self._last is not None:
            previous = _geometry(self._last)
            if (interval > self.MAX_INTERVAL + 1e-8
                    or _distance(previous, geom) > 1.25 + 12 * interval
                    or _scale(previous, geom) > 2.5):
                self._lost = True
        resumed = self._lost
        if resumed:
            self._interrupt()
            if not relink or interval > self.MAX_RELINK + 1e-8:
                self._reason = "No verified continuation after a gap or implausible jump."
                return []
            self._lost = False
        contact_ended = self._hand is True and hand is False
        self._last, self._seen, self._hand = box, t, hand
        if self._origin is None:
            self._origin = geom

        fractions = {k: _inside(box, z) for k, z in current.items()}
        # Disappearing containers cannot carry entry evidence across the gap.
        self._outside.intersection_update(current)
        for key, z in current.items():
            if z.kind != "shelf" and fractions[key] <= .10:
                self._outside.add(key)

        if self._closed:
            # A container leaving the camera is not evidence of a withdrawal.
            key = self._closed["destination"]
            outside = key in fractions and fractions[key] <= .10 and hand is True
            self._withdrawals = self._withdrawals + 1 if outside else 0
            if self._withdrawals >= 2:
                self._closed = None
                self._withdrawals = 0
                self._reason = "Product visibly withdrawn from container. Placement open."
                return [self._event("reopen", t, box, confidence, self._reason, key)]
            return []

        if not self._carried:
            displaced = _distance(self._origin, geom) >= self.DEPARTURE - 1e-8
            self._departing = self._departing + 1 if displaced else 0
            self._carried = self._departing >= 2
            if not self._carried:
                self._reason = "Awaiting sustained separation from the initial position."
                return []

        matches = [z for key, z in current.items() if
                   fractions[key] + 1e-8 >= (.60 if z.kind == "shelf" else .85)]
        target = matches[0] if len(matches) == 1 else None
        if target and any(f >= .45 and key != target.id for key, f in fractions.items()):
            target = None
        if (target is None or hand is True or resumed
                or (target.kind != "shelf" and target.id not in self._outside)):
            self._rest = None
            self._reason = "Missing unambiguous destination, entry or visible release."
            return []
        relative = _relative(box, target)
        if self._rest is None:
            if not (contact_ended or release):
                self._reason = "No observed hand separation at the destination."
                return []
            self._rest = _Rest(target, t, box, relative, confidence)
        else:
            rest = self._rest
            if (rest.zone.id != target.id or _distance(rest.anchor, relative) > self.REST_RADIUS + 1e-8
                    or _scale(rest.anchor, relative) > 1.55):
                self._rest = None
                self._reason = "Product did not settle at the observed release."
                return []
            rest.frames += 1
            rest.confidence = min(rest.confidence, confidence)
        rest = self._rest
        self._reason = "Awaiting sustained visible placement."
        if rest.frames >= self.REST_FRAMES and t - rest.start >= self.REST_TIME - 1e-8:
            self._closed = self._event(target.kind, rest.start, rest.box, rest.confidence,
                                       "Visible release and continued rest relative to the destination.",
                                       target.id, rest.frames)
            self._rest = None
            return [self.result()]
        return []
