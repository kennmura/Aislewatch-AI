"""Propose geometry review only. One observation cannot resolve two picked products."""
from dataclasses import dataclass
from itertools import combinations
from path29gate.gate import Sample,Calibration,Result,assess,_box,_text,_apart

@dataclass(frozen=True)
class Witness:
    index:int
    binding:tuple
    unit:str
    token:str
    rect:tuple
    count:int
    verified:bool=False

@dataclass(frozen=True)
class Frame:
    index:int
    seconds:float
    complete:bool
    units:tuple

@dataclass(frozen=True)
class Review:
    reasons:tuple
    items:tuple=()
    @property
    def state(self):return 'unresolved'

def hull(a,b):
    return min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])

def conflicts(boxes):
    # The hull is a conservative check for a possible crossing, not a filled position.
    last=None
    for row in boxes:
        if any(not _apart(a,b) for a,b in combinations(row,2)):return 'joint_overlap'
        if last is not None:
            spans=[hull(a,b) for a,b in zip(last,row,strict=True)]
            if any(not _apart(a,b) for a,b in combinations(spans,2)):return 'joint_crossing'
        last=row
    return None

def _run(paths,frames,cal):
    if type(paths) not in (tuple,list) or not 1<=len(paths)<=16:return Review(('invalid_pool',))
    if type(frames) not in (tuple,list) or not 1<=len(frames)<=1800:return Review(('no_inventory',))
    if not isinstance(cal,Calibration) or cal.calibrated is not True:return Review(('calibration',))
    binding=(cal.store,cal.camera,cal.revision)
    keys=set();units=[]
    for rows in paths:
        if type(rows) not in (list,tuple) or len(rows)!=len(frames):return Review(('window',))
        key=rows[0].item
        if not _text(key) or key in keys:return Review(('duplicate_unit',))
        keys.add(key);units.append(key)
    history=[];seen=set()
    for j,f in enumerate(frames):
        if not isinstance(f,Frame) or type(f.units)!=tuple or f.complete is not True or len(f.units)!=len(paths):
            return Review(('inventory_incomplete',))
        if type(f.index)!=int or f.index<0 or type(f.seconds) not in (float,int) or not 0<=f.seconds<float('inf'):
            return Review(('clock',))
        if j and (f.index!=frames[j-1].index+1 or not 0<f.seconds-frames[j-1].seconds<=.2+1e-8):return Review(('clock',))
        observations={}
        for w in f.units:
            if (not isinstance(w,Witness) or w.verified is not True or w.binding!=binding or
                    type(w.index)!=int or w.index!=f.index or type(w.count)!=int or w.count!=1):
                return Review(('unverified_cardinality',))
            if w.unit not in keys or w.unit in observations or not _text(w.token) or w.token in seen:
                return Review(('repeated_or_missing_witness',))
            seen.add(w.token)
            observations[w.unit]=_box(w.rect)
        row=[]
        for k,series in zip(units,paths):
            x=series[j]
            if (not isinstance(x,Sample) or x.item!=k or x.index!=f.index or x.seconds!=f.seconds
                or x.binding!=binding or x.observed is not True or x.unique is not True or x.conflict is not False
                or x.box is None or type(x.box)!=tuple or _box(x.box)!=observations[k]):
                return Review(('assignment',))
            row.append(x.box)
        history.append(tuple(row))
    veto=conflicts(history)
    if veto:return Review((veto,))
    return Review((),tuple((key,assess(series,cal,enabled=True)) for key,series in zip(units,paths)))

def review(paths,frames,cal,*,enabled=False):
    if enabled is not True:return Review(('disabled',))
    try:return _run(paths,frames,cal)
    except (ValueError,TypeError,KeyError,AttributeError,ArithmeticError,IndexError):
        return Review(('invalid_input',))
