"""Deterministic observations. Truth is separate from every detector input."""
from dataclasses import dataclass, replace
from aisle18.placement import Tracker
from aisle18.placement.compare import A, B, BLUE, bin_at, box
from aisle19.repeat import reconcile
from aisle19.repeat.fixtures import SOURCE, SAME, bins, flow, pair, path, raw, stream

SIMILAR = (.8,.6,0.)


@dataclass(frozen=True)
class Example:
    name: str
    expected: str
    data: dict
    zones: tuple
    frames: tuple
    repeats: int = 0
    removals: int = 0

    def inputs(self):
        return self.data,self.zones,self.frames


def trial(name,expected,objects,*,mobile=None,regrasp=False,edits=None,repeat=0):
    data=pair(objects) if regrasp else raw(flow("a",objects))
    zones=(A,B)
    samples=stream(objects)
    if mobile is not None:
        zones+=(mobile[0],)
        samples=[replace(f,mobile=(z,)) for f,z in zip(samples,mobile,strict=True)]
    for i,values in (edits or {}).items():
        samples[i]=replace(samples[i],**values)
    return Example(name,expected,data,zones,tuple(samples),repeat)


def shade(objects,indices,appearance=SIMILAR):
    return tuple(replace(o,appearance=appearance) if i in indices else o for i,o in enumerate(objects))


def examples():
    p=path()[:14]
    yield trial("different_shelf","shelf",p)
    yield trial("same_shelf","shelf",path(SAME)[:15])
    yield trial("return_regrasp","shelf",path(),regrasp=True,repeat=1)
    for typ in ("basket","cart"):
        x=[.13,.22,.33,.41,.46,.5,.52,.54,.56,.58,.60]
        mobile=[bin_at(z,typ) for z in [.5]*6+x[6:]]
        q=path(x,held=set(range(6)))
        yield trial("moving_"+typ,typ,q,mobile=mobile)
        yield trial("replacement_in_"+typ,"open",shade(q,[6]),mobile=mobile)
        data,frames,zones=bins(typ)
        yield Example("remove_"+typ,typ,data,zones,tuple(frames),removals=1)
        frames[6]=replace(frames[6],products=shade(frames[6].products,[0]))
        yield Example("other_removed_"+typ,"open",data,zones,tuple(frames))
    yield trial("one_frame_switch","open",shade(p,[8]))
    yield trial("similar_switch","open",shade(p,range(8,len(p))))
    yield trial("obvious_switch","open",shade(p,range(8,len(p)),BLUE))
    yield trial("rest_switch","open",shade(p,[10]))
    yield trial("switch_regrasp","open",shade(path(),[8]),regrasp=True)
    yield trial("changed_on_regrasp","shelf",shade(path(),[14]),regrasp=True)
    yield trial("no_observable_difference","open",p)
    yield trial("rotation_at_release","shelf",shade(p,[8]))
    jump=p[:8]+tuple(replace(o,box=box(.94)) for o in p[8:])
    yield trial("adjacent_substitution","open",jump)
    yield trial("legitimate_slide","shelf",jump)
    edge=[bin_at(.70)]*len(p)
    yield trial("competing_interior","open",p,mobile=edge)
    yield trial("shelf_beside_basket","shelf",p,mobile=edge)
    yield trial("overlapping_basket","open",p,mobile=[bin_at(.84)]*len(p))
    yield trial("occluded_predecessor","open",p,edits={4:{"products":()}})
    yield trial("true_after_occlusion","shelf",p,edits={4:{"products":()}})
    yield trial("lost_hand_en_route","open",p,edits={5:{"products":(replace(p[5],hand=None),)}})
    yield trial("lost_during_rest","open",p,edits={10:{"products":()}})
    yield trial("lost_on_release","open",p,edits={8:{"products":()}})
    yield trial("unobserved_hand","open",p,edits={8:{"products":(replace(p[8],hand=None),)}})
    yield trial("held_inside","open",tuple(replace(o,hand=True) for o in p))
    yield trial("bag_on_shelf","open",p,edits={i:{"blocked":(box(.84),)} for i in range(8,14)})
    yield trial("missing_coverage","open",p,edits={8:{"blocked":None}})
    yield trial("two_detections","open",p,edits={8:{"products":(p[8],p[8])}})
    yield trial("weak_at_release","open",p,edits={8:{"products":(replace(p[8],confidence=.2),)}})


def baseline(example):
    data,zones,frames=example.inputs()
    tracker=Tracker(zones)
    for f in frames:
        blocked=((0.,0.,1.,1.),) if f.blocked is None or f.mobile is None else f.blocked
        tracker.step(f.t,f.products,f.mobile or (),blocked=blocked)
    result=tracker.result()
    first=next((r for r in result["tracks"] if r["item_id"]=="pickup-1"),None)
    events=first["events"] if first else []
    rec=reconcile(data,zones,frames,source_sha256=SOURCE)
    return [events[0]["kind"] if events else "open",len(rec["fresh"]),len(rec["removals"])]


if __name__=="__main__":
    print("Generated software controls only. NO-GO.")
    for e in examples():
        print(e.name,[e.expected,e.repeats,e.removals],baseline(e))
