"""Development-only geometry checks for a rigid moving container. No decisions."""
from dataclasses import dataclass
import numpy as np
from numpy.linalg import LinAlgError

from aisle16.placement16 import Placement,_box,_distance,_geometry,_inside,_number,_relative,_scale
from aisle17.journey import _similarity
from aisle18.placement.frames import _limited
from aisle19 import repeat as r19
from aisle20 import placement
from aisle20.stereo.geometry import (CLOCK_TOL,DEPTH_TOL,Unclear,_fits,
    _project,_triangulate,_vec,calibrate,clocks,need,product_depth)


@dataclass(frozen=True)
class Bin:
    token: str
    kind: str
    width: float
    height: float


@dataclass(frozen=True)
class Sample:
    timestamp: float
    products: tuple
    containers: tuple
    primary_mark: tuple
    secondary_mark: tuple


@dataclass(frozen=True)
class Seen:
    primary: tuple
    secondary: tuple
    product: tuple
    zone: tuple
    hand: bool
    depth: float


def _rigid(cameras,first,second,measured,marks):
    """Recover the four corners. Independently observed noncentral mark checks pose."""
    def corners(zone):
        l,t,r,b=_box(zone.box)
        return ((l,t),(r,t),(r,b),(l,b))
    world=np.array([_triangulate(cameras,a,b) for a,b in zip(corners(first),corners(second))])
    width,height=_number(measured.width),_number(measured.height)
    need(.05<=width<=1 and .05<=height<=1,"unmeasured_bin")
    origin=world[0]
    expected=np.array([(0,0,0),(width,0,0),(width,height,0),(0,height,0)])
    need(np.max(np.abs(world-origin-expected))<=DEPTH_TOL/2,"unclear_perspective")
    dot=origin+np.array((.25*width,.20*height,0))
    for (matrix,_),mark in zip(cameras,marks):
        need(_fits(_project(matrix,dot),_vec(mark,2)),"bin_registration")
    return float(world[:,2].mean())


def _observe(frames,aux,rig,zones,measured,stop):
    shelves=[z for z in zones if z.kind=="shelf"]
    mobile=[z for z in zones if z.kind!="shelf"]
    need(len(mobile)==1 and measured.kind in {"basket","cart"},"competing_bins")
    need(2<=len(frames)<=301 and len(aux)==len(frames),"missing_samples")
    start=_number(frames[0].t)
    delay=clocks(rig,start,_number(frames[-1].t))
    cameras,shelf_depth,other_shelves=calibrate(rig,shelves)
    for i,(f,a) in enumerate(zip(frames,aux)):
        need(abs(_number(f.t)-start-i/10)<1e-6 and f.cut is False,"primary_clock")
        need(abs(_number(a.timestamp)-delay-f.t)<=CLOCK_TOL,"witness_clock")
    seen=[]
    for f,a in zip(frames,aux):
        r19._cancel(stop)
        need(all(type(group) is tuple and len(group)==1
                 for group in (f.products,a.products,f.mobile,a.containers))
             and type(f.blocked) is tuple and not f.blocked,"coverage")
        obj=f.products[0]
        need(type(obj.hand) is bool and _number(obj.confidence)>=Placement.MIN_CONFIDENCE,
             "missing_contact_or_product")
        one,two=f.mobile[0],a.containers[0]
        need(all(z.id==measured.token and z.kind==measured.kind
                 for z in (one,two,mobile[0])),"changed_bin")
        if not seen:
            need(_fits(one.box,mobile[0].box),"bin_origin")
        depth=_rigid(cameras,one,two,measured,(a.primary_mark,a.secondary_mark))
        boxes=(_box(obj.box),_box(a.products[0]))
        item=product_depth(cameras,*boxes)
        if not seen:
            need(obj.source in shelf_depth and abs(item-shelf_depth[obj.source])<=DEPTH_TOL
                 and _inside(boxes[1],other_shelves[obj.source])>=.6,"wrong_origin")
        else:
            last=seen[-1]
            for old,new in zip(last.zone,(one,two)):
                need(_distance(_geometry(old.box),_geometry(new.box))<=.5,"bin_jump")
            for old,new in zip(last.product,boxes):
                need(_distance(_geometry(old),_geometry(new))<=1.65,"product_jump")
        seen.append(Seen(_relative(boxes[0],one),_relative(boxes[1],two),
                         boxes,(one,two),obj.hand,item-depth))
    return seen,shelves,other_shelves


def _both(row):
    return [_inside(box,z) for box,z in zip(row.product,row.zone)]


def _stable(anchor,current):
    return (_distance(anchor,current)<=Placement.REST_RADIUS+1e-8 and _scale(anchor,current)<=1.55)


def _check(seen,shelves,other_shelves,first,events,measured):
    deposited=events[0]
    need(deposited["destination"]==measured.token and deposited["kind"]==measured.kind,
         "not_a_bin_placement")
    free=r19._tick(deposited["seconds"])-first
    rest=r19._tick(deposited["confirmed_at"])-first
    need(0<free<rest<len(seen) and (rest-free)/10>=Placement.REST_TIME,"insufficient_rest")
    need(any(max(_both(v))<=.10 for v in seen[:free]),"missing_entry")
    for i in range(free-1,len(seen)):
        v=seen[i]
        need(abs(v.depth)<=DEPTH_TOL,"off_plane")
        if i<=rest:
            for box,zones in zip(v.product,(shelves,other_shelves.values())):
                need(all(_inside(box,z)==0 for z in zones),"competing_shelf")
    anchor=seen[free-1]
    grasp=next((i for i in range(rest+1,len(seen)) if seen[i].hand),len(seen))
    for i in range(free-1,grasp):
        v=seen[i]
        need(v.hand is (i<free) and min(_both(v))>=.85,"missing_release")
        need(_stable(anchor.primary,v.primary) and _stable(anchor.secondary,v.secondary),
             "not_at_relative_rest")
    if len(events)==1:
        need(grasp==len(seen),"possible_removal")
        return "supported_rest"
    withdrawn=events[1]
    end=r19._tick(withdrawn["confirmed_at"])-first
    need(withdrawn["kind"]=="reopen" and withdrawn["destination"]==measured.token and
         withdrawn["episode"]==deposited["episode"] and grasp<end-1<len(seen)-1,
         "unsupported_withdrawal")
    contact=seen[grasp]
    need(min(_both(contact))>=.85 and _stable(anchor.primary,contact.primary)
         and _stable(anchor.secondary,contact.secondary),"missed_regrasp")
    need(all(v.hand for v in seen[grasp:]),"lost_regrasp")
    need(any(all(.10<f<.85 for f in _both(v)) for v in seen[grasp+1:end-1]),"missed_crossing")
    for v in seen[end-1:]:
        need(max(_both(v))<=.10,"unclear_exit")
        for old,new in zip(contact.product,v.product):
            need(_distance(_geometry(old),_geometry(new))>=Placement.DEPARTURE,
                 "only_bin_moved")
    return "supported_removal"


def _review(raw,zones,frames,rig,witness,measured,source_sha256,stop):
    r19._cancel(stop)
    zones,frames,witness=_limited(zones),_limited(frames,301),_limited(witness,301)
    view=_observe(frames,witness,rig,zones,measured,stop)
    result=placement.inspect(raw,zones,frames,source_sha256=source_sha256,stop=stop)
    need(len(result["flows"])==1 and not result["recovered"],"episode_count")
    # A P20 confirmation need not cover a later lookalike at exactly the same location.
    # Apply its origin and adjacent appearance checks to every observed product sample.
    origin=previous=frames[0].products[0]
    for frame in frames[1:]:
        r19._cancel(stop)
        current=frame.products[0]
        need(_similarity(origin,current)>=.87 and _similarity(previous,current)>=.90,
             "identity_change")
        previous=current
    key,=result["flows"]
    row=result["flows"][key]
    events=row["events"]
    need(row["reason"]=="observed" and len(events) in (1,2),"primary_"+row["reason"])
    need(result["removals"]==([key] if len(events)==2 else []),"removal_link")
    reason=_check(*view,r19._tick(frames[0].t),events,measured)
    r19._cancel(stop)
    return dict(reason=reason,state=row["state"],events=events,reopened=len(events)==2)


def review(raw,zones,frames,rig,witness,measured,*,source_sha256,stop=None):
    """No operational action. Ambiguity withholds the entire episode."""
    try:
        out=_review(raw,zones,frames,rig,witness,measured,source_sha256,stop)
    except Unclear as exc:
        out=dict(state="open",events=[],reopened=False,reason=str(exc))
    except (LookupError,TypeError,ValueError,ArithmeticError,LinAlgError,AttributeError):
        out=dict(state="open",events=[],reopened=False,reason="invalid_observations")
    return dict(out,research_only=True,commercial_release=False,alerts_enabled=False,staff=None)
