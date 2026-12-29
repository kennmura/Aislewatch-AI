"""Replay generated controls. No input paths, services or media."""
from dataclasses import replace
from json import dumps
from aisle20 import placement
from aisle20.placement.fixtures import SOURCE
from . import review
from .fixtures import CASES,clear,edit,face,paired,survey,views


def challenges():
    """Additional cases lack sufficient support, even if the primary looked valid."""
    e,r,w=clear()
    yield "clear",e,r,w
    yield "missing_sample",e,r,w[:22]+w[23:]
    yield "missing_product",e,r,edit(w,22,products=())
    yield "missing_at_rest",e,r,edit(w,31,products=())
    yield "two_products",e,r,edit(w,25,products=(face(.84),face(.85)))
    yield "burst_clock",e,r,edit(w,22,timestamp=w[22].timestamp+.006)
    yield "stream_skew",e,r,tuple(replace(v,timestamp=v.timestamp+.011) for v in w)
    yield "missing_sync",e,replace(r,pulses=r.pulses[:2]),w
    yield "pulse_drift",e,replace(r,pulses=(*r.pulses[:2],(1.3,1.34))),w
    yield "primary_skew",replace(e,frames=edit(e.frames,8,t=.812)),r,w
    yield "shifted_check",e,replace(r,check_points=edit(r.check_points,0,secondary=(.22,.27))),w
    yield "reused_control",e,replace(r,check_points=(*r.check_points[:3],r.controls[0])),w
    yield "missing_control",e,replace(r,controls=r.controls[:-1]),w
    yield "missing_zone",e,replace(r,planes=r.planes[:1]),w
    yield "wrong_zone",e,replace(r,planes=edit(r.planes,1,key="unrelated")),w
    yield "wrong_kind",e,replace(r,planes=edit(r.planes,1,kind="cart")),w
    yield "shifted_zone",e,replace(r,planes=edit(r.planes,1,secondary_box=(.2,.1,.5,.9))),w
    yield "wrong_primary",replace(e,zones=edit(e.zones,1,box=(.73,.1,1.,.9))),r,w
    same=lambda points:tuple(replace(a,secondary=a.primary) for a in points)
    yield "same_camera",e,replace(r,controls=same(r.controls),check_points=same(r.check_points)),w
    yield "wrong_origin",e,r,edit(w,0,products=(face(.13,.96),))
    yield "off_shelf",e,r,w[:21]+tuple(views(depth=.9))[21:]
    yield "reprojection_error",e,r,edit(w,24,products=((.732,.44,.812,.52),))
    yield "inconsistent_size",e,r,edit(w,24,products=((.732,.38,.833,.46),))
    yield "rest_jitter",e,r,edit(edit(w,25,products=(face(.862),)),26,products=(face(.885),))
    yield "cut",replace(e,frames=edit(e.frames,7,cut=True)),r,w
    for name in ("lost_on_release","lost_during_rest","lost_hand_en_route","weak_at_release","unobserved_hand",
                 "held_inside","bag_on_shelf","missing_coverage","two_detections","obvious_switch",
                 "moving_basket","moving_cart"):
        case=CASES[name]
        yield name,case,survey(case.zones),tuple(views(n=3*(len(case.frames)-1)+1))


def _row(name,e,r,w):
    try:
        primary=placement.inspect(*e.inputs(),source_sha256=SOURCE)["flows"]["a"]
    except ValueError as exc:
        if name not in ("primary_skew","cut"):
            raise
        primary=dict(state="rejected",reason=str(exc))
    extra=review(*e.inputs(),r,w,source_sha256=SOURCE)
    return dict(name=name,primary=primary["state"],primary_reason=primary["reason"],
                stereo=extra["state"],reason=extra["reason"],destination=extra["destination"])


def report():
    rows=[dict(_row(e.name,e,r,w),expected=e.expected) for e,r,w in paired()]
    counts={}
    for algo in ("primary","stereo"):
        yes=[row for row in rows if row[algo]=="shelf"]
        counts[algo]=dict(accepted=len(yes),withheld=len(rows)-len(yes),
                          supported_returns=sum(row["expected"]=="shelf" for row in yes),
                          false_placements=sum(row["expected"]=="open" for row in yes))
    probes=[_row(*trial) for trial in challenges()]
    return dict(generated_only=True,release="NO-GO",pairs=rows,paired_counts=counts,
                other_controls=probes,other_control_acceptances=[row["name"] for row in probes
                                                                if row["stereo"]=="shelf"])


if __name__=="__main__":
    print(dumps(report(),indent=2,allow_nan=False))
