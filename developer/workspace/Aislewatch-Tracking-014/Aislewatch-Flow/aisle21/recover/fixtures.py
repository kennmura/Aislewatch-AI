"""Synthetic temporal alignment challenges. No files or external data."""
from dataclasses import dataclass,replace
from hashlib import sha256
from random import Random

from aisle16.placement16 import Zone
from aisle20.placement.fixtures import bin_at,path,trial
from aisle20.mobile import Bin,Sample
from aisle20.mobile.fixtures import Scenario
from aisle20.stereo.fixtures import _plane,_ref,edit,survey

VARIANTS=("constant","measured","withdrawal","wrong_product","passing_in_front","conflict",
          "missing_product","bin_occlusion","unknown_contact","unknown_ending","corrupt_pulse",
          "unmeasured_drift","late_sample","missing_pulse")


@dataclass(frozen=True)
class Trajectory:
    index: int
    kind: str
    mirror: bool
    start: int
    release: int
    extra: int
    step: float
    bend: float
    offset: float
    rate: float
    seed: int


def generate(seed,count):
    rng=Random(seed)
    for i in range(count):
        yield Trajectory(i,("basket","cart")[i%2],bool((i//2)%2),rng.randint(1,50),
                         rng.randint(6,9),rng.randint(0,3),rng.uniform(.011,.018),
                         rng.uniform(-.003,.003),rng.uniform(.012,.033),
                         1+(-1 if (i+i//4)%2 else 1)*rng.uniform(.006,.009),seed)


def make(tr,variant):
    free=tr.release
    count=5+tr.extra
    x=[.5]+[.5+tr.step*j+tr.bend*(1 if j%2 else -1) for j in range(1,count+1)]
    bins=[.5]*free+x[1:]
    goods=[.13,.22,.33,.41,.46]+[.5]*(free-5)+x[1:]
    held=set(range(free))
    if variant in {"withdrawal","bin_occlusion","unknown_ending"}:
        k=len(bins)
        bins.extend(x[-1]+d for d in (0.,-.004,-.009,-.011,-.014))
        goods.extend(x[-1]+d for d in (0.,.07,.15,.18,.20))
        held.update(range(k,len(bins)))
        if variant=="unknown_ending":
            bins=bins[:k+2]
            goods=goods[:k+2]
    obs=path(goods,reverse=tr.mirror,held=held)
    if variant=="wrong_product":
        obs=edit(obs,free,appearance=(.8,.6,0.))
    if variant=="unknown_contact":
        obs=edit(obs,free,hand=None)
    bins=[1-v if tr.mirror else v for v in bins]
    zones=[bin_at(v,tr.kind) for v in bins]
    e=trial("synthetic",tr.kind,obs,mobile=zones)
    t0=tr.start/10
    times=[(tr.start+j)/10 for j in range(len(bins))]
    e=replace(e,frames=tuple(replace(f,t=t) for f,t in zip(e.frames,times,strict=True)))
    row=e.data["tracks"][0]
    row["proposal"]=row["seed_time"]=times[1]
    for p,t in zip(row["points"],times,strict=True):
        p[0]=t
    e.data["source_sha256"]=sha256(repr(("generated21",tr,e.frames)).encode()).hexdigest()
    rate=1. if variant=="constant" else tr.rate
    def secondary(t):
        return t0+tr.offset+rate*(t-t0)
    pulses=[]
    for k,t in enumerate((t0,t0+.43*(times[-1]-t0),times[-1]+.1)):
        b=secondary(t)
        if variant=="corrupt_pulse" and k==1:
            b+=.009
        if variant=="unmeasured_drift":
            b=t+tr.offset
        if variant!="missing_pulse" or k!=1:
            pulses.append((t,b))
    rig=replace(survey(e.zones[:2]),pulses=tuple(pulses))
    witness=[]
    for i,(t,b,x,obj) in enumerate(zip(times,zones,bins,obs,strict=True)):
        marker=_ref(x-.05,.28,1.)
        depth=.90 if variant=="passing_in_front" and i>=free-1 else 1.
        face=_plane(Zone("face","shelf",obj.box),depth).secondary_box
        container=Zone(b.id,b.kind,_plane(b,1.).secondary_box)
        timestamp=secondary(t)+(.00008 if i%2 else -.00008)
        if variant=="late_sample" and i==free:
            timestamp+=.012
        products=(face,)
        if i==free+1 and variant=="missing_product":
            products=()
        if i==free and variant=="conflict":
            products+=(tuple(c+(.013 if k%2==0 else 0) for k,c in enumerate(face)),)
        containers=() if i==free+2 and variant=="bin_occlusion" else (container,)
        witness.append(Sample(timestamp,products,containers,marker.primary,marker.secondary))
    expected={"constant":tr.kind,"measured":tr.kind,"withdrawal":"reopened"}.get(variant,"pending")
    physical="return"
    if variant in {"withdrawal","bin_occlusion"}:
        physical="withdrawal"
    elif variant in {"wrong_product","passing_in_front","conflict","unknown_contact","unknown_ending"}:
        physical="unconfirmed"
    return Scenario(variant,expected,e,rig,tuple(witness),Bin("store",tr.kind,.2,.4),physical)
