"""Generated geometry only. Never called by inference."""
from dataclasses import replace
from itertools import product

from aisle20.placement.fixtures import examples
from .geometry import Anchor,Plane,Rig,Witness

DELAY=.021
PAIRS=(
    ("different_shelf","no_observable_difference"),
    ("rotation_at_release","one_frame_switch"),
    ("legitimate_slide","adjacent_substitution"),
    ("shelf_beside_basket","competing_interior"),
    ("true_after_occlusion","occluded_predecessor"),
)
CASES={e.name:e for e in examples()}


def _ref(x,y,z):
    return Anchor((x,y,z),(.5+(x-.5)/z,.5+(y-.5)/z),
                  (.68+.8*(x-.725)/z,.5+.8*(y-.5)/z))


def _plane(zone,z):
    x,y,r,b=(.5+(v-.5)*z for v in zone.box)
    secondary=(*_ref(x,y,z).secondary,*_ref(r,b,z).secondary)
    return Plane(zone.id,zone.kind,(x,y,r,b,z),secondary)


def survey(zones,equipment_depth=1.):
    return Rig(tuple(_ref(*p) for p in product((.2,.8),(.2,.8),(.8,1.2))),
               tuple(_ref(*p) for p in ((.25,.39,.82),(.38,.59,1.06),(.68,.25,1.08),(.75,.73,.9))),
               tuple(_plane(z,1. if z.kind=="shelf" else equipment_depth) for z in zones),
               tuple((t,t+DELAY) for t in (0.,.6,1.3)))


def _path(j,motion):
    x=(.13,.22,.33,.44,.55,.66,.78,.84)
    i,k=divmod(j,3)
    if j<21:
        return x[i]+(x[i+1]-x[i])*k/3
    if motion=="slide":
        return .84+.1*min(j-21,3)/3
    if motion=="jump" and j>=24:
        return .94
    return .84


def face(x,z=1.):
    # Adjust the physical size at a different depth to keep the primary silhouette.
    u=.5+(x-.5)*z
    return (*_ref(u-.05*z,.5-.15*z,z).secondary,*_ref(u+.05*z,.5-.05*z,z).secondary)


def views(*,motion="still",collision=False,depth=1.,n=40):
    for j in range(n):
        objects=(face(_path(j,motion),depth),)
        if j==24 and collision:
            objects+=(face(.86),)
        yield Witness(j/30+DELAY,objects)


def paired():
    trials=(
        ((1.,dict(collision=True)),(1.,dict(collision=True))),
        ((1.,{}),(1.,{})),
        ((1.,dict(motion="slide")),(1.,dict(motion="jump"))),
        ((.65,{}),(1.,{})),
        ((1.,{}),(1.,{})),
    )
    for names,params in zip(PAIRS,trials,strict=True):
        for name,(depth,kw) in zip(names,params,strict=True):
            e=CASES[name]
            yield e,survey(e.zones,depth),tuple(views(**kw))


def clear():
    e=CASES["different_shelf"]
    return e,survey(e.zones),tuple(views())


def edit(data,i,**kw):
    return data[:i]+(replace(data[i],**kw),)+data[i+1:]
