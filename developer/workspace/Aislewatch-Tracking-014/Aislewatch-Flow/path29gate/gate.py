"""Necessary conditions for a placement review, never a closure or alert.

Inputs must come from trusted observation and calibration services. This module
cannot establish the truth of a supplied identity, registration or contact bit.
Only fixed calibrated interiors are supported in this isolated experiment.
"""
from dataclasses import dataclass
from aisle16.placement16 import Placement, Zone, _box, _number, _inside, _geometry, _distance, _scale


@dataclass(frozen=True)
class Surface:
    id: str
    kind: str
    rect: tuple
    approved: bool = False


@dataclass(frozen=True)
class Calibration:
    store: str
    camera: str
    revision: str
    surfaces: tuple
    calibrated: bool = False


@dataclass(frozen=True)
class Sample:
    index: int
    seconds: float
    box: tuple | None
    binding: tuple | None = None  # store, camera, calibration revision
    item: str | None = None
    observed: bool = False
    confidence: float | None = None
    unique: bool | None = None
    conflict: bool | None = None
    hand: bool | None = None
    # Nonempty and complete observation of relevant hands is required.
    hands: tuple | None = None
    coverage: bool = False
    release_seen: bool | None = None


@dataclass(frozen=True)
class Result:
    reasons: tuple
    destination: str | None = None

    @property
    def eligible_for_geometry_review(self):
        return not self.reasons and self.destination is not None

    @property
    def state(self):
        return "unresolved"


def _text(value):
    return type(value) is str and value.strip() != ""


def _apart(a,b):
    # Even touching boundaries are ambiguous.
    return a[2]<b[0] or b[2]<a[0] or a[3]<b[1] or b[3]<a[1]


def _check(rows,cal):
    errors=set()
    if not rows:
        return Result(("empty",))
    binding=None
    if (not isinstance(cal,Calibration) or cal.calibrated is not True or not cal.surfaces
        or not all(_text(v) for v in (cal.store,cal.camera,cal.revision))):
        errors.add("uncalibrated")
    else:
        binding=(cal.store,cal.camera,cal.revision)
        ids=set()
        for zone in cal.surfaces:
            if not isinstance(zone,Surface) or not _text(zone.id) or zone.id in ids:
                errors.add("invalid_registry")
                continue
            ids.add(zone.id)
            _box(zone.rect)

    releases=[]
    for i,row in enumerate(rows):
        if not isinstance(row,Sample):
            return Result(("invalid_sample",))
        if binding is None or binding!=row.binding:
            errors.add("unbound_camera")
        if type(row.index) is not int or row.index<0 or _number(row.seconds)<0:
            errors.add("clock")
        if i and (row.index != rows[i-1].index+1 or
                  not 0 < row.seconds-rows[i-1].seconds <= Placement.MAX_INTERVAL+1e-8):
            errors.add("gap")
        if not _text(row.item) or row.item!=rows[0].item or row.unique is not True or row.conflict is not False:
            errors.add("identity")
        if row.observed is not True or row.box is None:
            errors.add("not_visible")
        else:
            box=_box(row.box)
            if i and rows[i-1].box is not None:
                old=_geometry(_box(rows[i-1].box))
                cur=_geometry(box)
                if (_scale(old,cur)>2.5 or
                    _distance(old,cur)>1.25+12*(row.seconds-rows[i-1].seconds)):
                    errors.add("discontinuity")
        if row.confidence is None or not Placement.MIN_CONFIDENCE<=_number(row.confidence)<=1:
            errors.add("confidence")
        if type(row.hand) is not bool or row.coverage is not True or type(row.hands) is not tuple or not row.hands:
            errors.add("hand_unknown")
        elif row.box is not None:
            hands=tuple(_box(h) for h in row.hands)
            separate=all(_apart(row.box,h) for h in hands)
            if row.hand is False and not separate:
                errors.add("hand_overlap")
            if row.hand is True and separate:
                errors.add("unsupported_contact")
        if row.release_seen is True:
            releases.append(i)
        elif row.release_seen is not False:
            errors.add("release_unknown")
    if len(releases)!=1:
        errors.add("release_count")
    if errors:
        return Result(tuple(sorted(errors)))

    r=releases[0]
    if (r<3 or rows[0].hand or not all(s.hand for s in rows[1:r])
        or any(s.hand for s in rows[r:])):
        return Result(("contact_sequence",))
    if (len(rows)-r<Placement.REST_FRAMES or
        rows[-1].seconds-rows[r].seconds+1e-8<Placement.REST_TIME):
        return Result(("dwell",))

    def surface(box):
        hits=[s for s in cal.surfaces if not _apart(s.rect,box)]
        if len(hits)!=1:
            return None
        target=hits[0]
        if target.approved is not True or target.kind not in ("shelf","basket"):
            return None
        zone=Zone(target.id,target.kind,target.rect)
        return zone if _inside(box,zone)>=1.-1e-8 else None

    source=surface(rows[0].box)
    if not source or source.kind!="shelf" or surface(rows[1].box)!=source:
        return Result(("source",))
    dest=surface(rows[r-1].box)
    if not dest or any(surface(s.box)!=dest for s in rows[r:]):
        return Result(("destination",))
    if not any(_apart(s.box, source.box) for s in rows[2:r]):
        return Result(("departure",))
    if dest.kind=="basket" and not _apart(rows[0].box,dest.box):
        return Result(("entry",))
    anchor=_geometry(rows[r-1].box)
    for row in rows[r:]:
        now=_geometry(row.box)
        if _distance(anchor,now)>Placement.REST_RADIUS or _scale(anchor,now)>1.55:
            return Result(("movement",))
    # Require the original geometric proposal too. Do not return its event.
    baseline=Placement(rows[0].item,[Zone(z.id,z.kind,z.rect) for z in cal.surfaces
                                   if z.approved is True and z.kind in ("shelf","basket")],
                       source=source.id)
    for s in rows:
        baseline.update(s.seconds,s.item,s.box,s.confidence,hand=s.hand,release=s.release_seen)
    check=baseline.result()
    if check["kind"]!=dest.kind or check["destination"]!=dest.id:
        return Result(("baseline_geometry",))
    return Result((),dest.id)


def assess(rows,cal=None,*,enabled=False):
    """Disabled by default. Every result stays unresolved, including positive controls."""
    if enabled is not True:
        return Result(("disabled",))
    if type(rows) not in (list,tuple):
        return Result(("invalid_input",))
    try:
        return _check(rows,cal)
    except (ValueError,TypeError,AttributeError,ArithmeticError):
        return Result(("invalid_input",))
