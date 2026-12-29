"""P18. Offline product observations only. No video capture or delivery channel."""
from math import hypot
from dataclasses import dataclass
from itertools import islice

from aisle16.placement16 import (
    Placement, Zone, _box, _geometry, _index, _inside, _number, _scale, _relative,
)
from aisle17.journey import (
    Observation, Tracker as PreviousTracker, _Episode, _similarity,
    equipment, describe as color_descriptor,
)


def describe(frame_bgr, box):
    """Color plus panel layout, computed solely inside the observed product crop."""
    import numpy as np
    base = color_descriptor(frame_bgr, box)
    l, t, r, b = _box(box)
    height, width = frame_bgr.shape[:2]
    patch = frame_bgr[round(t*height):round(b*height), round(l*width):round(r*width)]
    if min(patch.shape[:2]) < 4:
        raise ValueError("Insufficient product detail")
    descriptor = list(base)
    for band in np.array_split(patch, 2):
        for panel in np.array_split(band, 2, axis=1):
            codes = (panel.astype(np.int32) >> 6) @ np.array([1, 4, 16])
            counts = np.bincount(codes.ravel(), minlength=64)
            descriptor.extend(np.sqrt(counts / counts.sum()))
    return tuple(descriptor)


def contact(states):
    """Combine per-product hand contacts. None means coverage is incomplete."""
    values = tuple(states)
    if any(v is not None and type(v) is not bool for v in values):
        raise ValueError("Expected explicit contact observations")
    if True in values:
        return True
    return False if values and None not in values else None


@dataclass(frozen=True)
class _Exclusion:
    box: tuple


@dataclass
class _Frame:
    blockers: tuple = ()
    unstable: frozenset = frozenset()


class _GuardedEpisode(_Episode):
    def __init__(self, *args, frame):
        self.frame = frame
        self.last_target = None
        self.evidence = []
        self.outside = {}
        self.entered = set()
        self.bin_anchor = None
        super().__init__(*args)

    def snapshot(self):
        return dict(super().snapshot(), observations=self.evidence)

    def _entry(self, obj, mobile, relink):
        # A bin can move under a completely stationary product. Require the
        # product itself to advance toward the previously seen interior.
        if (relink or obj is None or obj.hand is None or
                any(_inside(obj.box, z) > 0 for z in self.frame.blockers)):
            self.outside.clear()
            self.entered.clear()
            return
        current = {z.id:z for z in mobile if z.id not in self.frame.unstable}
        self.outside = {k:v for k,v in self.outside.items() if k in current}
        self.entered.intersection_update(current)
        x, y, w, h = _geometry(obj.box)
        for key, zone in current.items():
            inside = _inside(obj.box, zone)
            if inside <= .10:
                self.entered.discard(key)
                self.outside[key] = (x,y,w,h,zone)
            elif inside >= .85 and obj.hand is True and key in self.outside:
                a,b,u,v,prior = self.outside[key]
                l,t,r,d = prior.box
                dx = (max(l,min(a,r))-a)/u
                dy = (max(t,min(b,d))-b)/v
                if hypot(dx,dy) and ((x-a)*dx/u+(y-b)*dy/v)/hypot(dx,dy) > Placement.REST_RADIUS:
                    self.entered.add(key)

    def _target(self, box, mobile):
        # Never reinterpret an unapproved bag or occluded area as an interior.
        if any(_inside(box, z) > 0 for z in self.frame.blockers):
            return None
        surfaces = [z for z in self.core._calibrated.values() if z.kind == "shelf"]
        hits = [(z, _inside(box, z)) for z in (*surfaces, *mobile)]
        eligible = [z for z, fraction in hits if fraction >= .15]
        if len(eligible) != 1:
            return None
        z = eligible[0]
        if z.id in self.frame.unstable or (z.kind != "shelf" and z.id not in self.entered):
            return None
        if _inside(box, z)+1e-8 < (.60 if z.kind == "shelf" else .85):
            return None
        return z.id

    def append(self, t, obj, mobile, relink=False, conflict=False):
        self._entry(obj, mobile, relink)
        if obj is None:
            self.last_target = None
            self.evidence.append(dict(t=t, observed=False, conflict=conflict))
            return super().append(t, None, mobile, conflict=conflict)

        core = self.core
        self.points.append([t, *obj.box, obj.confidence])
        target = self._target(obj.box, mobile)
        # A hand disappearing before entry cannot establish release. A handoff
        # remains contact until every hand is visibly separated from the item.
        valid = (obj.hand is True or
                 (obj.hand is False and self.pickup is not None and target is not None and
                  self.last_target == target and not relink))
        relative = None
        if target is not None:
            zone = next((z for z in mobile if z.id == target), core._calibrated[target])
            relative = _relative(obj.box, zone)
        self.evidence.append(dict(t=t, observed=True, hand=obj.hand,
                                  target=target, relative=relative, relink=relink,
                                  held_in_target=bool(obj.hand and target),
                                  separation_supported=valid and obj.hand is False,
                                  similarity=_similarity(self.first, obj)))
        # Changed equipment cannot carry stale entry evidence. Include every
        # visible interior in _target even when the core must forget that bin.
        stable = [z for z in mobile if z.id not in self.frame.unstable]
        closed = core.result()
        if closed["kind"] in {"basket", "cart"}:
            # A shopping bin moving away from a motionless item is not a
            # withdrawal. The product itself must leave its observed position.
            bin_zone = next((z for z in stable if z.id==closed["destination"]),None)
            if bin_zone is None or relink:
                self.bin_anchor = None
                valid = False
            elif _inside(obj.box,bin_zone)>=.85 and obj.hand is False:
                self.bin_anchor = _geometry(obj.box)
            elif obj.hand is True and _inside(obj.box,bin_zone)<=.10:
                if self.bin_anchor is None:
                    valid = False
                else:
                    x,y,_,_ = _geometry(obj.box)
                    a,b,w,h = self.bin_anchor
                    valid = valid and hypot((x-a)/w,(y-b)/h)>Placement.REST_RADIUS
        if not valid:
            core._interrupt()
        self.events.extend(core.update(t, core.item_id, obj.box, obj.confidence,
                                       hand=obj.hand if valid else None, zones=stable,
                                       relink=relink or self.interrupted))
        if closed["kind"]=="unresolved" and core.result()["kind"] in {"basket","cart"}:
            self.bin_anchor = _geometry(obj.box)
        self.interrupted = False
        self.last_target = target if valid else None
        self.previous_hand = obj.hand
        if self.pickup is not None:
            return
        a, b, w, h = _geometry(self.first.box)
        x, y, _, _ = _geometry(obj.box)
        departed = hypot((x-a)/w, (y-b)/h) >= Placement.DEPARTURE
        self.held = self.held+1 if departed and obj.hand is True and not relink else 0
        if self.held >= 2:
            self.pickup = dict(kind="pickup", item_id=core.item_id, source=core.source,
                               seconds=self.points[-2][0], confirmed_at=t,
                               initial_score=self.first.confidence,
                               match_score=_similarity(self.first, obj),
                               verified=False, alert=False)


class Tracker(PreviousTracker):
    """Short session with 0.17 mutual assignment and stricter visual evidence."""
    def __init__(self, zones):
        super().__init__(zones)
        self.frame = _Frame()

    def _new(self, t, obj, mobile, product, source):
        if self._episodes >= self.MAX_EPISODES:
            raise OverflowError("Recording exceeded journey budget")
        self._episodes += 1
        return _GuardedEpisode(f"pickup-{self._episodes}", product, self.zones.values(),
                               source, t, obj, mobile, frame=self.frame)

    def _validate(self, t, objects, mobile):
        super()._validate(t, objects, mobile)
        keep = []
        reliable = {z.id for z in mobile if z.id not in self.frame.unstable}
        for track in self._tracks:
            state = track.episode.core.result()
            lost_bin = (state["kind"] in {"basket","cart"}
                        and state["destination"] not in reliable)
            if lost_bin or t-track.last_seen > Placement.MAX_INTERVAL+1e-8:
                self._stats["continuity_lost"] += 1
                self._finish(track)
            elif any(o.source is not None and o.confidence>=Placement.MIN_CONFIDENCE
                     and track.distance(o,t) is not None
                     and not (state["kind"]=="shelf" and o.source==state["destination"]
                              and o.hand is True and not track.missing
                              and _inside(o.box,self.shelves[o.source])>=.60)
                     for o in objects):
                # A fresh acquisition anchor cannot double as the previous
                # package's arrival. End ambiguous continuity before assignment.
                track.episode.append(t,None,mobile,conflict=True)
                self._stats["disputes"] += 1
                self._finish(track)
            else:
                keep.append(track)
        self._tracks = keep

    def step(self, t, observations, mobile=(), *, blocked=()):
        """Supply product observations, visible equipment and ineligible boxes.

        Use blocked for personal bags, uncertain equipment, occluded interiors
        and other exclusion regions. They never become accepted destinations.
        """
        t = _number(t)
        mobile = tuple(islice(mobile, 65))
        blocked = tuple(islice(blocked, 65))
        observations = tuple(islice(observations, 65))
        if max(len(mobile), len(blocked), len(observations)) > 64:
            raise OverflowError("Too many regions")
        blockers = tuple(_Exclusion(_box(b)) for b in blocked)
        PreviousTracker._validate(self,t,observations,mobile)
        observations = tuple(o for o in observations
                             if not any(_inside(o.box,b)>0 for b in blockers))
        prior = _index(self._previous_mobile)
        unstable = set()
        for key, current in _index(mobile).items():
            if key not in prior:
                if self._last >= 0:
                    unstable.add(key)
                continue
            a, b = _geometry(prior[key].box), _geometry(current.box)
            delta = hypot((a[0]-b[0])/a[2], (a[1]-b[1])/a[3])
            if (_scale(a,b) > 1.4 or delta > .25+2*(t-self._last)
                    or t-self._last > Placement.MAX_INTERVAL+1e-8):
                unstable.add(key)
        self.frame.blockers = blockers
        self.frame.unstable = frozenset(unstable)
        super().step(t, observations, mobile)

    def result(self):
        report = super().result()
        report.update(version="0.18-placement", research_only=True)
        return report
