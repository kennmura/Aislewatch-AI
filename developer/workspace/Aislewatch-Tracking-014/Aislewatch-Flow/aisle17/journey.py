"""Experimental product-only association for one short, calibrated camera session.

The input is a set of product observations per frame, not detector IDs. A
source is an independently detected pickup anchor. Never supply a hand, bag,
inferred position, or unseen test annotation as a product observation.
"""
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from math import hypot

from aisle16.placement16 import (
    Placement, Zone, _box, _geometry, _index, _inside, _key, _number, _scale,
)

VID_SCHEMA = "veesion-io/YOLOV@a9c99ad38e78eb7fc4cf863b06db5cfcacd92578:VID_classes"


def equipment(schema, class_id, approved, token, interior):
    """Translate a verified class order. An object box is not an interior."""
    if schema != VID_SCHEMA or approved is not True or type(class_id) is not int:
        return None
    kind = {5:"basket", 10:"cart", 12:"cart"}.get(class_id)
    return Zone(token, kind, interior) if kind else None


def _unit(features):
    values = tuple(_number(x) for x in features)
    if not 1 <= len(values) <= 1024 or min(values) < 0 or not max(values):
        raise ValueError("Expected a nonnegative, nonempty product descriptor")
    norm = hypot(*values)
    if norm == float("inf"):
        raise ValueError("Invalid descriptor magnitude")
    return tuple(x / norm for x in values)


def describe(frame_bgr, box):
    """Global and central color histograms, with no frame or crop retention."""
    import cv2
    import numpy as np
    if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image")
    h, w = frame_bgr.shape[:2]
    l, t, r, b = _box(box)
    patch = frame_bgr[round(t*h):round(b*h), round(l*w):round(r*w)]
    if min(patch.shape[:2]) < 2:
        raise ValueError("Product crop too small")
    patch = cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA)
    features = []
    for part in (patch, patch[5:-5, 5:-5]):
        bins = np.right_shift(part, 6).astype(np.int32)
        counts = np.bincount((bins @ np.array([1, 4, 16])).ravel(), minlength=64)
        features.extend(np.sqrt(counts / counts.sum()))
    return _unit(features)


@dataclass(frozen=True)
class Observation:
    box: tuple
    appearance: tuple
    confidence: float
    hand: bool | None = None
    source: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "box", _box(self.box))
        object.__setattr__(self, "appearance", _unit(self.appearance))
        object.__setattr__(self, "confidence", _number(self.confidence))
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence outside [0,1]")
        if self.hand is not None and type(self.hand) is not bool:
            raise ValueError("Hand evidence must be True, False or None")
        if self.source is not None:
            _key(self.source)


def _similarity(a, b):
    return min(1., sum(x*y for x, y in zip(a.appearance, b.appearance)))


def _overlap(a, b):
    x, y, u, v = a.box
    X, Y, U, V = b.box
    intersection = max(0, min(u, U)-max(x, X))*max(0, min(v, V)-max(y, Y))
    return intersection / min((u-x)*(v-y), (U-X)*(V-Y))


class _Episode:
    """Each confirmed pickup gets a unique journey and stays auditable."""
    def __init__(self, key, product, zones, source, t, first, mobile):
        self.core = Placement(key, zones, source)
        self.product = product
        self.start, self.first = t, first
        self.pickup = None
        self.points = []
        self.events = []
        self.held = 0
        self.interrupted = False
        self.previous_hand = None
        self.append(t, first, mobile)

    def append(self, t, obj, mobile, relink=False, conflict=False):
        p = self.core
        if obj is None:
            self.points.append([t, None, None, None, None, 0.])
            p.update(t, p.item_id, None, 0., observed=False, conflict=conflict, zones=mobile)
            self.held = 0
            self.previous_hand = None
            self.interrupted = True
            return
        self.points.append([t, *obj.box, obj.confidence])
        # Unknown hand evidence during possible rest cancels the release.
        unknown = self.previous_hand is False and obj.hand is None
        self.events.extend(p.update(t, p.item_id, obj.box, obj.confidence,
                                    observed=not unknown, hand=obj.hand, zones=mobile,
                                    relink=relink or self.interrupted))
        self.interrupted = unknown
        self.previous_hand = obj.hand
        if self.pickup is not None:
            return
        a, b, w, h = _geometry(self.first.box)
        x, y, _, _ = _geometry(obj.box)
        departed = hypot((x-a)/w, (y-b)/h) >= Placement.DEPARTURE
        self.held = self.held+1 if departed and obj.hand is not False and not relink else 0
        if self.held >= 2:
            self.pickup = dict(kind="pickup", item_id=p.item_id, source=p.source,
                               seconds=self.points[-2][0], confirmed_at=t,
                               initial_score=self.first.confidence,
                               match_score=_similarity(self.first, obj),
                               verified=False, alert=False)

    def snapshot(self):
        return dict(item_id=self.core.item_id, product_id=self.product, assisted=False,
                    pickup=self.pickup, points=self.points, events=self.events,
                    placement=self.core.result())


class _Track:
    def __init__(self, product, episode):
        self.product = product
        self.episode = episode
        self.last = self.anchor = episode.first
        self.last_seen = episode.start
        self.vx = self.vy = 0.
        self.missing = False

    def distance(self, obj, t):
        """An appearance anchor limits drift even after many small updates."""
        age = t-self.last_seen
        old, new = _geometry(self.last.box), _geometry(obj.box)
        scale = _scale(old, new)
        x, y, w, h = old
        dx, dy = new[0]-x, new[1]-y
        recovery = self.missing or age > Placement.MAX_INTERVAL
        anchor = _similarity(obj, self.anchor)
        recent = _similarity(obj, self.last)
        if (scale > (1.6 if recovery else 2.2)
                or anchor < (.87 if recovery else .62)
                or recent < (.9 if recovery else .68)):
            return None
        radius = 1.25 + 12*age
        step = hypot(dx/w, dy/h)
        residual = hypot((dx-self.vx*age)/w, (dy-self.vy*age)/h)
        if step > radius or (recovery and (residual > 1.6 or step > 3.)):
            return None
        return (.46*(1-anchor) + .24*(1-recent) + .20*residual/radius
                + .07*step/radius + .03*(scale-1))

    def observe(self, obj, t):
        x, y, *_ = _geometry(self.last.box)
        u, v, *_ = _geometry(obj.box)
        dt = t-self.last_seen
        self.vx = .7*(u-x)/dt + .3*self.vx
        self.vy = .7*(v-y)/dt + .3*self.vy
        self.last, self.last_seen, self.missing = obj, t, False


def _choices(edges, count):
    """Prefer abstention over arbitrarily resolving a close contest."""
    winners = {}
    disputed = set()
    for i in range(count):
        ranked = sorted(edges.get(i, ()))
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[1][0]-ranked[0][0] < .075:
            disputed.add(i)
        else:
            winners[i] = ranked[0][1]
    return winners, disputed


class Tracker:
    """Short, bounded offline session. Never emits alerts or handles payments."""
    MAX_ACTIVE = 32
    MAX_SAMPLES = 18000
    MAX_EPISODES = 2000

    def __init__(self, zones):
        self.zones = _index(zones)
        self.shelves = {k:z for k,z in self.zones.items() if z.kind == "shelf"}
        if not self.shelves or len(self.zones) > 64:
            raise ValueError("Expected 1–64 zones including a shelf")
        self._tracks = []
        self._records = []
        self._last = -1.
        self._dimension = None
        self._recent = deque(maxlen=24)
        self._previous_mobile = ()
        self._episodes = 0
        self._products = 0
        self._stats = Counter(samples=0, relinks=0, disputes=0, gaps=0, expired=0)

    def _new(self, t, obj, mobile, product, source):
        if self._episodes >= self.MAX_EPISODES:
            raise OverflowError("Recording exceeded journey budget")
        self._episodes += 1
        return _Episode(f"pickup-{self._episodes}", product, self.zones.values(),
                        source, t, obj, mobile)

    def _finish(self, tr):
        if tr.episode.pickup:
            self._records.append(tr.episode.snapshot())

    def _validate(self, t, objects, mobile):
        if t < 0 or t <= self._last:
            raise ValueError("Non-increasing camera clock")
        if len(objects) > 64 or self._stats["samples"] >= self.MAX_SAMPLES:
            raise OverflowError("Recording exceeded input limits")
        for k, zone in _index(mobile).items():
            if (zone.kind == "shelf" or k not in self.zones
                    or self.zones[k].kind != zone.kind):
                raise ValueError("Unknown or incompatible equipment")
        dimension = self._dimension
        for obj in objects:
            if not isinstance(obj, Observation):
                raise ValueError("Expected a product observation")
            if obj.source is not None and obj.source not in self.shelves:
                raise ValueError("Unknown source shelf")
            dimension = dimension or len(obj.appearance)
            if len(obj.appearance) != dimension:
                raise ValueError("Product descriptor dimension changed")
        self._dimension = dimension

    def _carried_in(self, t, obj):
        x, y, w, h = _geometry(obj.box)
        for when, frame in reversed(self._recent):
            if t-when > Placement.MAX_RELINK:
                break
            for prior in frame:
                if prior.hand is not True or _inside(prior.box, self.shelves[obj.source]) > .1:
                    continue
                a, b, u, v = _geometry(prior.box)
                if (max(w/u, u/w, h/v, v/h) < 1.6
                        and hypot((x-a)/w, (y-b)/h) < 1.25 + 8*(t-when)
                        and _similarity(prior, obj) >= .9):
                    return True
        return False

    def step(self, t, observations, mobile=()):
        """Consume one frame including all currently visible approved interiors.

        Supply an empty list for occlusion or a missing camera sample. Boxes
        ignored for association are never interpolated in exported points.
        """
        t = _number(t)
        objects, mobile = tuple(observations), tuple(mobile)
        self._validate(t, objects, mobile)
        self._last = t
        self._stats["samples"] += 1
        objects = [o for o in objects if o.confidence >= Placement.MIN_CONFIDENCE]
        collided = set()
        for j, obj in enumerate(objects):
            for k in range(j):
                if _overlap(obj, objects[k]) >= .45:
                    collided.update((j, k))
        active, by_track, by_object = [], {}, {}
        for tr in self._tracks:
            if t-tr.last_seen > Placement.MAX_RELINK+1e-8 or (
                    not tr.episode.pickup and t-tr.episode.start > 2.):
                self._finish(tr)
                self._stats["expired"] += 1
                continue
            i = len(active)
            active.append(tr)
            for j, obj in enumerate(objects):
                cost = tr.distance(obj, t)
                if cost is not None:
                    by_track.setdefault(i, []).append((cost, j))
                    by_object.setdefault(j, []).append((cost, i))
        best_j, uncertain_i = _choices(by_track, len(active))
        best_i, uncertain_j = _choices(by_object, len(objects))
        blocked = collided | uncertain_j
        for i in uncertain_i:
            blocked.update(j for _, j in by_track[i])
        unsafe = uncertain_i | {i for j in blocked for _, i in by_object.get(j, ())}
        survivors = []
        used = set()
        for i, tr in enumerate(active):
            j = best_j.get(i)
            if i in unsafe or (j is not None and best_i.get(j) != i):
                # No reassignment after an unresolved contest or merged box.
                tr.episode.append(t, None, mobile, conflict=True)
                self._stats["disputes"] += 1
                self._finish(tr)
                continue
            survivors.append(tr)
            if j is None:
                tr.episode.append(t, None, mobile)
                tr.missing = True
                self._stats["gaps"] += 1
                continue
            used.add(j)
            obj = objects[j]
            relink = tr.missing or t-tr.last_seen > Placement.MAX_INTERVAL
            self._stats["relinks"] += int(relink)
            previous = tr.episode.core.result()
            if previous["kind"] == "shelf" and obj.hand is True and not relink:
                source = previous["destination"]
                if (_inside(obj.box, self.shelves[source]) >= .60
                        and obj.source in (None, source)):
                    self._finish(tr)
                    tr.episode = self._new(t, obj, mobile, tr.product, source)
                elif (_inside(tr.last.box, self.shelves[source]) >= .60
                      and tr.last.hand is False and obj.source is None):
                    self._finish(tr)
                    tr.episode = self._new(tr.last_seen, tr.last, self._previous_mobile,
                                           tr.product, source)
            if t > tr.episode.start:
                tr.episode.append(t, obj, mobile, relink=relink)
            tr.observe(obj, t)
        for j, obj in enumerate(objects):
            if j in used or j in blocked or j in by_object or obj.source is None:
                continue
            hits = [z.id for z in (*self.shelves.values(), *mobile)
                    if _inside(obj.box, z) >= .45]
            if hits != [obj.source] or _inside(obj.box, self.shelves[obj.source]) < .60:
                self._stats["unanchored"] += 1
                continue
            if self._carried_in(t, obj):
                self._stats["incoming_held"] += 1
                continue
            if len(survivors) >= self.MAX_ACTIVE:
                raise OverflowError("Too many simultaneous products")
            self._products += 1
            product = f"product-{self._products}"
            ep = self._new(t, obj, mobile, product, obj.source)
            survivors.append(_Track(product, ep))
        self._tracks = survivors
        self._recent.append((t, objects))
        self._previous_mobile = mobile

    def result(self):
        """Detached 0.16 review-compatible snapshot with measured gaps."""
        tracks = self._records + [tr.episode.snapshot() for tr in self._tracks
                                  if tr.episode.pickup is not None]
        return dict(version="0.17", mode="automatic", tracks=deepcopy(tracks),
                    stats=dict(self._stats), started=self._episodes,
                    alerts_enabled=False, commercial_release=False)
