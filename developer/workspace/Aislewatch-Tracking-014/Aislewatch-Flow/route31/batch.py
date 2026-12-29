"""Group distinct unit observations, one recording scope, never record a disposition."""
from collections import Counter
from dataclasses import dataclass
from math import dist,isfinite
from edge import markers as m,vision as v

MAX_UNITS=16
MAX_SECONDS=60


@dataclass
class Active:
    episode:int
    basket:bool=False
    invalid:int=0


class Observer:
    """Feed one short continuous recording. A sighting is never a verified action."""
    def __init__(self,areas):
        if not m.valid_route(areas):
            raise v.VisionError("Review region calibration.")
        # Use the same shelf crossing rule for a basket, so both directions
        # are observed. The caller still supplies a single fixed approved interior.
        self.regions=[m.Crossings("tag_shelf",areas[j:j+4]) for j in range(0,len(areas),4)]
        self.open={}
        self.prior={}
        self.last=-1
        self.serial=0
        self.ended=False
        self.count=0

    def finish(self):
        self.ended=True
        for area in self.regions:
            area.finish()
        self.open.clear()
        self.prior.clear()

    def step(self,points,tick):
        if (self.ended or type(tick) is not int or tick!=self.last+1 or tick>=MAX_SECONDS*v.FPS or
            type(points) is not list or len(points)>2*MAX_UNITS):
            self.finish()
            raise v.VisionError("Incomplete or oversized session.")
        counts=Counter()
        valid={}
        for tag,x,y in points:
            if (type(tag) is not int or not 0<=tag<100 or any(
                    type(n) not in (int,float) or not isfinite(n) or not 0<=n<=1 for n in (x,y))):
                self.finish()
                raise v.VisionError("Unusable marker samples.")
            counts[tag]+=1
            valid[tag]=(x,y)
        valid={k:p for k,p in valid.items() if counts[k]==1}
        if len(valid)>MAX_UNITS:
            self.finish()
            raise v.VisionError("Too many simultaneous observations.")
        self.last=tick
        records=[]
        peak=tick-m.DWELL+1
        def add(key,kind,zone=0):
            records.append(dict(episode=self.open[key].episode,action=kind,zone=zone,
                                 tick=tick if kind=="gap" else peak))
        # Lose the association at the first interruption, regardless of
        # whether the same number returns later. Never look up older roots.
        for key,state in sorted(tuple(self.open.items())):
            if key in valid:
                sides=[a.side(*valid[key]) for a in self.regions]
                state.invalid=state.invalid+1 if None in sides else 0
            if (key not in valid or key not in self.prior or dist(valid[key],self.prior[key])>.30 or
                    state.invalid>m.MAX_GAP):
                add(key,"gap")
                del self.open[key]
        self.prior=valid
        points=[(k,*p) for k,p in sorted(valid.items())]
        crossings={}
        for i,area in enumerate(self.regions,1):
            for event in area.matches(points,tick):
                out=event["kind"]=="item_removed"
                crossings.setdefault(event["tag_id"],[]).append((i,out))
        for key,items in sorted(crossings.items()):
            exits=[i for i,out in items if out]
            enters=[i for i,out in items if not out]
            basket=len(self.regions)
            if len(exits)>1 or len(enters)>1:
                if key in self.open:
                    add(key,"gap")
                    del self.open[key]
                continue
            if exits:
                src=exits[0]
                if src==basket:
                    if key in self.open and self.open[key].basket:
                        add(key,"basket_exit",src)
                        self.open[key].basket=False
                else:
                    if key in self.open:
                        add(key,"gap")
                    self.serial+=1
                    self.open[key]=Active(self.serial)
                    add(key,"shelf_exit",src)
            if enters and key in self.open:
                target=enters[0]
                if target==basket:
                    add(key,"basket_seen",target)
                    self.open[key].basket=True
                elif not self.open[key].basket:
                    add(key,"shelf_seen",target)
                    del self.open[key]
                else:
                    add(key,"gap")
                    del self.open[key]
        if not records:
            return None
        self.count+=1
        if self.count>v.FILE_EVENTS or len(records)>3*MAX_UNITS:
            self.finish()
            raise v.VisionError("Observation budget exceeded.")
        first=min(r["tick"] for r in records)
        return dict(kind="tag_review",offset=first/v.FPS,features=None,observations=records,
            decision_tick=tick,reason="Check the visible item, hand separation and resting place. Movement alone cannot confirm placement.")


class Reader:
    def __init__(self,areas):
        self.read=m.Markers("tag_route",areas)
        self.events=Observer(areas)

    def step(self,raw,index):
        return self.events.step(self.read.positions(raw),index)

    def finish(self):
        self.events.finish()
        self.read.finish()
        return None
