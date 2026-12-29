"""Calibrated ideal input generators only. No media, services or observed labels."""
from dataclasses import dataclass,replace
from aisle16.placement16 import Zone
from aisle18.placement.compare import box
from aisle20.placement.fixtures import SOURCE,bin_at,path,trial
from aisle20.stereo.fixtures import DELAY,_plane,_ref,edit,face,survey
from . import Bin,Sample


@dataclass(frozen=True)
class Scenario:
    name: str
    expected: str
    e: object
    rig: object
    witness: tuple
    measured: Bin
    physical: str

    def inputs(self):
        return (*self.e.inputs(),self.rig,self.witness,self.measured)


def fixture(kind,variant):
    centers=[.5]*6+[.52,.55,.56,.58,.60]
    goods=[.13,.22,.33,.41,.46,.50]+centers[6:]
    held=set(range(6))
    expected=kind
    physical="return"
    if variant=="post_rest_switch":
        centers.append(.60)
        goods.append(.60)
        physical="unconfirmed"
    if variant=="reverse":
        centers[6:]=[.52,.55,.57,.54,.53]
        goods[6:]=centers[6:]
    if variant in {"remove","carried_away","bin_only","missed_grasp","incomplete","occluded_exit",
                   "replacement","missed_crossing","missing_after_rest","hand_stays_free"}:
        centers.extend([.6,.59,.58,.57,.56])
        goods.extend([.60,.66,.74,.76,.76])
        held.update(range(11,16))
        physical="withdrawal"
        expected="reopened" if variant=="remove" else "pending"
        if variant=="incomplete":
            centers=centers[:-2]
            goods=goods[:-2]
        if variant=="missed_grasp":
            held.remove(11)
        if variant=="missed_crossing":
            goods[12:]=[.735,.76,.77,.77]
        if variant in {"bin_only","carried_away","hand_stays_free"}:
            physical="unconfirmed"
            if variant!="hand_stays_free":
                centers[11:]=[.60,.53,.45,.39,.37]
                goods[11:]=[.60]*5
            if variant!="bin_only":
                held=set(range(6))
    p=path(goods,held=held)
    depths=[1.-.01*max(0,i-5) if variant=="approach" else 1. for i in range(len(goods))]
    if variant=="approach":
        p=tuple(replace(item,box=box(x,scale=1/d)) for item,x,d in zip(p,goods,depths))
    if variant=="replacement":
        p=edit(p,12,appearance=(.8,.6,0.))
        physical="unconfirmed"
    if variant=="post_rest_switch":
        p=edit(p,11,appearance=(.8,.6,0.))
    if variant=="no_contact":
        p=edit(p,6,hand=None)
    if variant=="occluded_primary":
        edits={8:dict(mobile=())}
    else:
        edits={}
    bins=[bin_at(x,kind,scale=1/d) for x,d in zip(centers,depths)]
    e=trial(variant,kind,p,mobile=bins,edits=edits)
    rig=replace(survey(e.zones[:2]),pulses=tuple((t,t+DELAY) for t in (0.,.45,len(p)/10)))
    tracks=[]
    for i,(x,u,z) in enumerate(zip(centers,goods,bins,strict=True)):
        d=depths[i]
        zone=Zone(z.id,kind,_plane(z,d).secondary_box)
        ref=_ref(.45+(x-.5)*d,.38-.1*d,d)
        t=i/10+DELAY
        depth=.90 if variant=="passing_in_front" and i>=5 else d
        product=_plane(Zone("face","shelf",p[i].box),depth).secondary_box
        tracks.append(Sample(t,(product,),(zone,),ref.primary,ref.secondary))
    w=tuple(tracks)
    measured=Bin("store",kind,.2,.4)
    if variant in {"passing_in_front","competing_bins","same_id_wrong_kind"}:
        physical="unconfirmed"
    if variant=="occluded_bin":
        w=edit(w,7,containers=())
    if variant=="missing_product":
        w=edit(w,8,products=())
    if variant=="missing_after_rest":
        w=edit(w,11,products=())
    if variant=="occluded_exit":
        w=edit(w,13,containers=())
    if variant=="two_products":
        w=edit(w,7,products=(face(.55),face(.57)))
    if variant=="competing_bins":
        second=bin_at(.54,kind,"extra")
        e=replace(e,zones=(*e.zones,second),
                  frames=tuple(replace(f,mobile=(*f.mobile,second)) for f in e.frames))
        second=Zone("extra",kind,_plane(second,1.).secondary_box)
        w=tuple(replace(v,containers=(*v.containers,second)) for v in w)
    if variant=="same_id_wrong_kind":
        w=edit(w,7,containers=edit(w[7].containers,0,kind="cart" if kind=="basket" else "basket"))
    if variant=="wrong_registration":
        w=edit(w,8,secondary_mark=(.5,.45))
    if variant=="malformed_width":
        measured=replace(measured,width=.3)
    if variant=="perspective":
        l,t,r,b=w[8].containers[0].box
        w=edit(w,8,containers=edit(w[8].containers,0,box=(l,t,r+.014,b)))
    if variant=="clock_drift":
        w=tuple(replace(a,timestamp=a.timestamp+.0008*i) for i,a in enumerate(w))
    if variant=="sync_drift":
        rig=replace(rig,pulses=(rig.pulses[0],(.45,.46),rig.pulses[2]))
    if variant=="missing_time":
        w=w[:6]+w[7:]
    if variant not in {"variable_speed","reverse","approach","remove"}:
        expected="pending"
    return Scenario(kind+"_"+variant,expected,e,rig,w,measured,physical)


def cases():
    for kind in ("basket","cart"):
        for variant in ("variable_speed","reverse","approach","remove","passing_in_front","competing_bins",
                        "occluded_bin","missing_product","occluded_primary","two_products",
                        "no_contact","same_id_wrong_kind","wrong_registration","malformed_width",
                        "perspective","clock_drift","sync_drift","missing_time","incomplete",
                        "bin_only","carried_away","hand_stays_free","missed_crossing","missed_grasp",
                        "missing_after_rest","occluded_exit","replacement","post_rest_switch"):
            yield fixture(kind,variant)
