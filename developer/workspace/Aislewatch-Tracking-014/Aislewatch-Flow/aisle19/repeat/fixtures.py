"""Deterministic generated inputs only. No footage, learned models or labels."""
from dataclasses import replace
from hashlib import sha256

from aisle18.placement import Observation, Tracker
from aisle18.placement.compare import A, B, RED, box, bin_at
from aisle18.repeat import continues
from . import Frame

SOURCE = sha256(b"R19 fabricated session, 10 Hz").hexdigest()
OUT = [.13, .22, .33, .44, .55, .66, .78, .84]
BACK = [.84, .73, .62, .51, .4, .29, .18]
SHELVES = OUT + [.84]*6 + BACK + [.18]*5
SAME = OUT[:5] + [.44, .33, .21, .16] + [.16]*6 + [.16, .27, .38, .49]


def path(xs=SHELVES, *, y=.40, color=RED, held=None, reverse=False):
    if held is None:
        held = set(range(9 if xs is SAME else 8)) | set(range(15 if xs is SAME else 14, 21))
    return tuple(Observation(box(1-x if reverse else x, y), color, .94, i in held,
                             (B.id if reverse else A.id) if not i else None)
                 for i,x in enumerate(xs))


def stream(*paths):
    return [Frame(i/10, tuple(objects), (), ()) for i,objects in enumerate(zip(*paths, strict=True))]


def flow(name, p, index=1):
    return dict(item_id=name, proposal=index/10, seed_time=index/10, temporal=True,
                points=[[i/10, *obj.box, obj.confidence] for i,obj in enumerate(p)], disputes=[])


def raw(*flows, incoming=()):
    """Recreate D18 overlap and retention logic with an explicit incoming cue."""
    ordered = sorted(flows, key=lambda row:row["proposal"])
    marks = {}
    for i,r in enumerate(ordered):
        earlier = [p["item_id"] for p in ordered[:i] if continues(p,r)]
        key = r["item_id"]
        marks[key] = dict(earlier=earlier, conflict=len(earlier)>1, carried_in=key in incoming)
    kept = [k for k,m in marks.items() if not m["earlier"] and not m["carried_in"]]
    return dict(tracks=list(ordered), marks=marks, retained=kept, source_sha256=SOURCE,
                research_only=True, staff=None, placement=None, alerts_enabled=False,
                commercial_release=False, no_seed=[])


def pair(p, n=15):
    return raw(flow("a",p),flow("b",p,n),incoming=["b"])


def bins(kind):
    p = path([.13,.22,.33,.41,.46,.5,.5,.5,.5,.5,.5,.59,.68,.77,.84,.84,.84,.84,.84,.84],
             held=set(range(6))|set(range(11,15)))
    target = bin_at(kind=kind)
    return pair(p,12), [replace(f,mobile=(target,)) for f in stream(p)], (A,B,target)


def baseline():
    p = path()
    first = raw(flow("a",p), flow("b",p,15), incoming=["b"])
    tracker = Tracker([A,B])
    for f in stream(p):
        tracker.step(f.t, f.products)
    rows = tracker.result()["tracks"]
    assert first["marks"]["b"] == dict(earlier=["a"], conflict=False, carried_in=True)
    assert first["retained"] == ["a"]
    assert len(rows)==2 and rows[0]["product_id"]==rows[1]["product_id"]
    assert rows[0]["placement"]["destination"] == rows[1]["pickup"]["source"] == B.id
    print("Generated A to B to A. D18 retained",len(first["retained"]),
          "of",len(rows),"P18 pickup episodes. Second mark",first["marks"]["b"])
    return first


if __name__=="__main__":
    baseline()
