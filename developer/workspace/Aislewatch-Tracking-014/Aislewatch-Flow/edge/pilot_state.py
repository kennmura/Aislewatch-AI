"""Per-product decisions. Evidence here never authorizes an automatic action."""
from dataclasses import dataclass
from math import isfinite
from .pilot_features import infer,temporal,weights,PHASES

SCHEMA="veesion-io/YOLOV@a9c99ad38e78eb7fc4cf863b06db5cfcacd92578:VID_classes"
def destination(e,shelves):
    if (not e.pickup_id or e.pickup_id!=e.observed_item or e.conflicting is not False
            or not all(v is True for v in (e.separated,e.continuous_or_verified_link,e.release_visible,e.stable_after_release))):
        return 'open'
    if e.shelf_id:
        return 'shelf' if e.shelf_id in shelves and e.class_id is None else 'open'
    if (e.schema!=SCHEMA or type(e.class_id) is not int or e.approved_receptacle is not True
            or e.inside_interior is not True):
        return 'open'
    return {5:"basket",10:"cart",12:"cart"}.get(e.class_id,'open')

@dataclass(frozen=True)
class Observation:
    time:float
    box:list
    offset:float
    speed:float
    hand:bool
    zone:str|None=None
    container:str|None=None
    inside:bool=False
    stable:bool=False
    prior_stock:bool=False
    visible:bool=True
    conflict:bool=False
    boundary:bool=False
    confidence:float=0.
    equipment_ok:bool=False
    gap:bool=False

class Episode:
    def __init__(self,key,source,shelves,*,learned=True):
        self.key=key
        self.source=source
        self.shelves=set(shelves)
        self.state='candidate'
        self.time=-1
        self.still=None
        self.at=None
        self.seen_hand=False
        self.release_phase=False
        self.contact=False
        self.last_hand=-100.
        self.notified=False
        self.history=[]
        self.learned=learned
        self.confirm=0
        self.ready=False
        self.phase='idle'
        self.after=0
        self.conflict=False

    def emit(self,o,kind,reason,dest=None):
        return dict(item_id=self.key,kind=kind,seconds=round(o.time,5),box=list(o.box),
                    confidence=float(min(1,max(0,o.confidence))),verified=False,source=self.source,
                    destination=dest,reason=reason)

    def update(self,o):
        if not isfinite(o.time) or o.time<=self.time:raise ValueError("Nonmonotonic observation")
        previous=self.time
        self.time=o.time
        if previous>=0 and o.time-previous>.35:
            self.conflict=True
        if o.conflict:self.conflict=True
        if not o.visible or self.conflict or o.gap:
            self.still=None;self.at=None;self.confirm=0;self.after=0
            self.contact=False;self.release_phase=False;self.last_hand=-100.;self.seen_hand=False
            return []
        if o.hand:
            self.contact=True
            self.seen_hand=True;self.last_hand=o.time
        if o.prior_stock and self.state=='candidate':self.ready=True
        inbin=o.container in ('basket','cart') and o.inside and o.equipment_ok
        self.history.append((o.offset,o.speed,o.hand,o.zone in self.shelves,inbin,o.stable,1))
        self.history=self.history[-6:]
        if self.learned:
            self.phase=PHASES[int(infer(weights()['phase'],[temporal(self.history)])[0].argmax())]
        moving=o.speed>.10
        if self.state=='candidate':
            self.confirm=self.confirm+1 if self.ready and o.offset>=.65 and self.seen_hand and o.time-self.last_hand<=.5 else 0
            if self.confirm>=3 and (not self.learned or self.phase in ('departure','carry','held')):
                self.state='held'
                return [self.emit(o,'pickup','Stock patch separated and traveled with adjacent interaction evidence. Confirm the item.')]
            return []
        if self.state=='shelf':return []
        if self.state in ('basket','cart'):
            if o.hand and not inbin and moving:
                self.after+=1
                if self.after>=2:
                    self.state='held';self.still=None;self.at=None;self.notified=False
                    return [self.emit(o,'reopen','Product appears to have left the container. Check continuity.')]
            else:self.after=0
            return []
        target=o.zone if o.zone in self.shelves and not o.container else o.container if inbin and not o.zone else None
        if not o.hand and not self.at and o.time-self.last_hand>.35:
            self.contact=False
        if target and o.stable and not o.hand and self.contact:
            if self.at and self.at!=target:
                self.contact=False;self.still=None;self.at=None
                return []
            if self.still is None:
                self.still=o.time;self.at=target
            if self.phase==('deposit' if inbin else 'return'):
                self.release_phase=True
            if o.time-self.still>=.4-1e-6 and (not self.learned or self.release_phase):
                self.state=target if inbin else "shelf"
                return [self.emit(o,self.state,'Observed hand withdrawal and stable item in an accepted area. Verify the release.',target)]
        else:
            self.still=None;self.at=None;self.release_phase=False
            if not o.hand and not target:self.contact=False
        if o.boundary and not target and o.hand and not self.notified:
            self.notified=True
            return [self.emit(o,'review','Tracked product still held at configured coverage boundary. Review placement only.')]
        return []

    def end(self,o):
        if self.state=='held':
            self.state='unresolved'
            return [self.emit(o,'unresolved','No visible release. Keep open without a staff alert.')]
        return []
