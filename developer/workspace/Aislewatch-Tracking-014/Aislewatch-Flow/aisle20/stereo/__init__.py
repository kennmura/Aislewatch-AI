"""Bounded private two-view shelf evidence check. No live camera or person input."""
from numpy.linalg import LinAlgError

from aisle16.placement16 import Placement,_box,_distance,_geometry,_inside,_number,_scale
from aisle18.placement.frames import _limited
from aisle19 import repeat as r19
from aisle20 import placement
from .geometry import CLOCK_TOL,DEPTH_TOL,Unclear,calibrate,clocks,need,product_depth


def _observe(frames,aux,rig,zones,stop):
    need(2<=len(frames)<=301 and len(aux)==3*(len(frames)-1)+1,"sample_coverage")
    first=_number(frames[0].t)
    delay=clocks(rig,first,_number(frames[-1].t))
    cameras,depth,secondary=calibrate(rig,zones)
    equipment={z.id:z for z in zones if z.kind!="shelf"}
    # Verify all timestamps and shared regions before considering products.
    for i,f in enumerate(frames):
        need(f.cut is False and abs(_number(f.t)-first-i/10)<1e-6,"primary_clock")
        need(type(f.mobile) is tuple and len(f.mobile)==len(equipment)
             and {z.id:z for z in f.mobile}==equipment,"equipment_changed")
    for j,v in enumerate(aux):
        need(abs(_number(v.timestamp)-delay-first-j/30)<=CLOCK_TOL,"witness_clock")
    depths=[]
    boxes=[]
    for j,v in enumerate(aux):
        r19._cancel(stop)
        need(type(v.products) is tuple and len(v.products)==1,"ambiguous_witness")
        rect=_box(v.products[0])
        if boxes:
            old,new=_geometry(boxes[-1]),_geometry(rect)
            need(_distance(old,new)<=1.25+12/30 and _scale(old,new)<=2.2,"witness_discontinuity")
        boxes.append(rect)
        if not j%3:
            f=frames[j//3]
            need(type(f.products) is tuple and len(f.products)==1 and type(f.blocked) is tuple
                 and not f.blocked and type(f.products[0].hand) is bool,
                 "primary_gap_or_conflict")
            depths.append(product_depth(cameras,f.products[0].box,rect))
    source=frames[0].products[0].source
    need(source in secondary and secondary[source].kind=="shelf"
         and abs(depths[0]-depth[source])<=DEPTH_TOL
         and _inside(boxes[0],secondary[source])>=.60,"source_alignment")
    return depths,depth,secondary,boxes


def _verify_release(view,frames,zones,event):
    positions,depth,secondary,boxes=view
    key=event["destination"]
    need(key in depth and event["kind"]=="shelf" and secondary[key].kind=="shelf","unsupported_target")
    origin=r19._tick(frames[0].t)
    free=r19._tick(event["seconds"])-origin
    end=r19._tick(event["confirmed_at"])-origin
    need(0<free<end<len(frames) and (end-free)/10>=Placement.REST_TIME,"incomplete_rest")
    for i in range(free-1,end+1):
        need(abs(positions[i]-depth[key])<=DEPTH_TOL,"wrong_depth")
        obj=frames[i].products[0]
        need(obj.hand is (i<free),"missing_primary_contact")
        for z in zones:
            if z.id!=key and _inside(obj.box,z)>0:
                need(abs(depth[z.id]-depth[key])>2*DEPTH_TOL,"coincident_regions")
    start=(free-1)*3
    anchor=_geometry(boxes[3*free])
    previous=None
    for j in range(start,end*3+1):
        rect=boxes[j]
        need(_inside(rect,secondary[key])>=.60 and
             all(_inside(rect,z)==0 for k,z in secondary.items() if k!=key),"witness_zone")
        here=_geometry(rect)
        if previous is not None:
            need(_distance(previous,here)<=Placement.REST_RADIUS+1e-8 and
                 _scale(previous,here)<=1.55,"witness_jump")
        if j>=free*3:
            need(_distance(anchor,here)<=Placement.REST_RADIUS+1e-8 and
                 _scale(anchor,here)<=1.55,"witness_not_at_rest")
        previous=here


def _run(raw,zones,frames,rig,witness,source_sha256,stop):
    r19._cancel(stop)
    zones=_limited(zones)
    frames=_limited(frames,301)
    witness=_limited(witness,901)
    view=_observe(frames,witness,rig,zones,stop)
    base=placement.inspect(raw,zones,frames,source_sha256=source_sha256,stop=stop)
    need(len(base["flows"])==1 and not base["recovered"] and not base["removals"],"episode_count")
    key,=base["flows"]
    result=base["flows"][key]
    original=result["reason"]
    # Only a geometric veto can be adjudicated by an alternate geometric test.
    replacement={"jump_at_release":"motion","destination_conflict":"exclusive"}.get(original)
    if replacement:
        candidate=placement._compare(raw,zones,frames,source_sha256,stop,
                                     placement.CHECKS-{replacement})
        result=candidate["flows"][key]
    need(result["state"]=="shelf" and len(result["events"])==1,"primary_"+result["reason"])
    event=result["events"][0]
    _verify_release(view,frames,zones,event)
    r19._cancel(stop)
    return dict(state="shelf",destination=event["destination"],reason="two_view_support",
                initial=original,release=event["seconds"],confirmed_at=event["confirmed_at"])


def review(raw,zones,frames,rig,witness,*,source_sha256,stop=None):
    """A shelf proposal only. Evidence failures leave the item open. No fallbacks."""
    try:
        result=_run(raw,zones,frames,rig,witness,source_sha256,stop)
    except Unclear as e:
        result=dict(state="open",destination=None,reason=str(e))
    except (ValueError,TypeError,LookupError,AttributeError,ArithmeticError,LinAlgError):
        result=dict(state="open",destination=None,reason="invalid_observations")
    return dict(result,research_only=True,commercial_release=False,alerts_enabled=False,staff=None)
