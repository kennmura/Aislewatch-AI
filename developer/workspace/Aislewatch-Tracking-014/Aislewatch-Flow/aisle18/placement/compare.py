"""P18 deterministic comparison on observation sequences. Uses no camera input."""
import json
import platform
from pathlib import Path
from hashlib import sha256
import numpy as np
import cv2

from aisle17 import journey as old
from . import Tracker, Observation, Zone, describe, contact

A = Zone("original", "shelf", (0, .1, .25, .9))
B = Zone("other", "shelf", (.75, .1, 1, .9))
RED, BLUE = (1,0,0), (0,0,1)


def bin_at(x=.5, kind="basket", token="store", scale=1):
    return Zone(token, kind, (x-.1*scale, .4-.2*scale, x+.1*scale, .4+.2*scale))


def box(x, y=.4, scale=1):
    return (x-.05*scale, y-.05*scale, x+.05*scale, y+.05*scale)


def item(x, hand=True, *, y=.4, shade=RED, seed=None, score=.94, scale=1):
    return Observation(box(x, y, scale), shade, score, hand, seed)


def lift(*bins, cls=Tracker, hand=True, shade=RED):
    engine = cls([A, B, *bins])
    for i, x in enumerate([.13,.24,.35]):
        engine.step(.2*i, [item(x, hand, seed=A.id if not i else None, shade=shade)], bins)
    return engine


def finish(engine, x, t, hand=False, *, count=3, mobile=(), shade=RED, **options):
    for i in range(count):
        engine.step(t+.2*i, [item(x, hand, shade=shade)], mobile, **options)
    return engine


def kind(e):
    rows = e.result()["tracks"]
    if not rows:
        return "no pickup"
    row, = rows
    return row["placement"]["kind"]


def panel_pair(descriptor):
    patch = np.zeros((64,64,3), np.uint8)
    patch[:,:32,0] = 255
    patch[:,32:,2] = 255
    return tuple(descriptor(frame, (0,0,1,1)) for frame in (patch, patch[:,::-1]))


def scenarios(cls=Tracker, descriptor=describe):
    output = {}
    e = lift(cls=cls)
    e.step(.6, [item(.64)])
    output["no_contact_inside_shelf"] = kind(finish(e,.82,.8))
    mobile = [bin_at()]
    e = lift(*mobile, cls=cls)
    output["no_contact_inside_basket"] = kind(finish(e,.52,.6,mobile=mobile))
    e = lift(hand=None, cls=cls)
    output["unknown_contact"] = kind(e)
    e = lift(cls=cls)
    e.step(.6, [])
    e.step(.8, [item(.54)])
    e.step(1., [item(.8)])
    output["gap_400ms"] = kind(finish(e,.8,1.2))
    e = lift(bin_at(.89), cls=cls)
    e.step(.6, [item(.5)], mobile)
    output["equipment_teleport"] = kind(finish(e,.5,.8,mobile=mobile))
    original, replacement = panel_pair(descriptor)
    e = lift(cls=cls, shade=original)
    e.step(.6,[item(.64,shade=original)])
    e.step(.8,[item(.82,shade=original)])
    output["same_colors_swapped_panels"] = kind(finish(e,.82,1.,shade=replacement))
    e = lift(cls=cls)
    e.step(.6,[item(.64)])
    e.step(.8,[item(.82)])
    # Legacy 0.17 lacks a mask input. Record this difference explicitly.
    options = dict(blocked=[box(.82)]) if cls is Tracker else {}
    output["personal_bag_over_shelf"] = kind(finish(e,.82,1.,**options))
    e = lift(cls=cls)
    e.step(.6, [item(.16)])
    output["return_same_shelf"] = kind(finish(e,.16,.8))
    e = lift(cls=cls)
    e.step(.6, [item(.64)])
    e.step(.8, [item(.82)])
    output["return_different_shelf"] = kind(finish(e,.82,1.))
    for container in ("cart","basket"):
        e = lift(bin_at(kind=container),cls=cls)
        for index,x in enumerate([.44,.4,.35,.35,.35,.35]):
            e.step(.6+.2*index, [item(.35,index<3)], [bin_at(x,container)])
        output["stopped_under_held_"+container] = kind(e)
        e = lift(bin_at(kind=container),cls=cls)
        for index,x in enumerate([.46,.48,.51,.54]):
            e.step(.6+.2*index, [item(x,index==0)], [bin_at(x,container)])
        output["moving_"+container] = kind(e)
    return output


def report():
    directory = Path(__file__).resolve().parent
    files = [directory/n for n in ("__init__.py","compare.py","frames.py","test_placement.py","PLAN.md")]
    app = directory.parents[1]
    files += [app/"aisle17"/"journey.py",app/"aisle16"/"placement16.py"]
    return dict(status="NO-GO", research_only=True, staff=None, commercial_metrics=None,
                data="Deterministic fixtures. No cameras, footage or deployment.",
                difference="Only P18 receives a bag exclusion mask in personal_bag_over_shelf.",
                python=platform.python_version(), numpy=np.__version__, cv=cv2.__version__,
                sha256={f.relative_to(app).as_posix():sha256(f.read_bytes()).hexdigest() for f in files},
                prior=scenarios(old.Tracker,old.describe), candidate=scenarios())


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
