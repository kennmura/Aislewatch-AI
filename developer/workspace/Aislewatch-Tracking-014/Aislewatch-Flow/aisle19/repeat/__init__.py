"""R19 offline research. Join D18 proposals to a fresh P18 observation replay.

Never reads camera input, emits an alert or makes a placement or sale decision.
Pass all D18 tracks, including suppressed proposals, before V18 reranking.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from math import ceil
import re

from aisle16.placement16 import (
    Placement, _box, _distance, _geometry, _inside, _key, _number, _scale,
)
from aisle16.history import as_size
from aisle16.follow import iou
from aisle18.placement import Tracker
from aisle18.replay import collisions
from aisle18.repeat import continues


@dataclass(frozen=True)
class Frame:
    """Products are independent P18 observations. Unknown coverage must be None."""
    t: float
    products: tuple
    mobile: tuple | None
    blocked: tuple | None
    cut: bool = False


def _tick(t):
    t = _number(t)
    if t < 0 or abs(t*10-round(t*10))>1e-5:
        raise ValueError("Expected D18 10 Hz clock")
    return round(t*10)


def _cancel(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("Cancelled")


def _index(raw, source, stop):
    if (not isinstance(source,str) or not re.fullmatch("[0-9a-f]{64}",source)
            or raw["source_sha256"]!=source or raw["research_only"] is not True
            or raw["commercial_release"] is not False or raw["alerts_enabled"] is not False
            or raw["staff"] is not None or raw["placement"] is not None or raw["no_seed"]!=[]):
        raise ValueError("Need complete same-recording D18 research inputs")
    if len(raw["tracks"]) > 128:
        raise OverflowError("Too many hypotheses for one offline segment")
    paths, rects = {}, {}
    for row in raw["tracks"]:
        _cancel(stop)
        key = _key(row["item_id"])
        if key in paths or row["temporal"] is not True or row["disputes"]!=[]:
            raise ValueError("Need unique unfiltered D18 rows")
        if len(row["points"])>512:
            raise OverflowError("Oversized D18 path")
        # F18 proposals use 15 Hz. NanoTrack samples and seeds use 10 Hz.
        if _number(row["proposal"])<0:
            raise ValueError("Expected nonnegative time")
        paths[key] = row
        values = rects[key] = {}
        last = -1
        for t,l,u,r,b,c in row["points"]:
            i = _tick(t)
            if i<=last or not 0<=_number(c)<=1:
                raise ValueError("Invalid D18 samples")
            last = i
            if l is None:
                if (u,r,b,c)!=(None,None,None,0):
                    raise ValueError("Invalid missing observation")
            elif c >= Placement.MIN_CONFIDENCE:
                values[i] = _box((l,u,r,b))
        if _tick(row["seed_time"]) not in values:
            raise ValueError("Missing seed observation")
    if paths.keys()!=raw["marks"].keys():
        raise ValueError("Incomplete D18 marks")
    ordered = sorted(paths,key=lambda k:paths[k]["proposal"])
    kept = set()
    for i,key in enumerate(ordered):
        _cancel(stop)
        mark = raw["marks"][key]
        earlier = [k for k in ordered[:i] if continues(paths[k],paths[key])]
        if (mark["earlier"]!=earlier or mark["conflict"] is not (len(earlier)>1)
                or type(mark["carried_in"]) is not bool):
            raise ValueError("Inconsistent D18 history")
        if not earlier and not mark["carried_in"]:
            kept.add(key)
    if raw["retained"]!=[k for k in paths if k in kept]:
        raise ValueError("D18 selection changed")
    return paths,rects,kept


def _unique_links(paths, episodes, stop):
    """Timing is insufficient. Require mutual, unopposed spatial agreement."""
    links = {}
    votes = Counter()
    for key,flow in paths.items():
        _cancel(stop)
        hits = []
        for eid,row in episodes.items():
            when = row["pickup"]["seconds"]
            if abs(flow["proposal"]-when)>Placement.MAX_INTERVAL+1e-8:
                continue
            if continues(row,flow) and continues(row,dict(flow,seed_time=when)):
                hits.append(eid)
                votes[eid] += 1
        if len(hits)==1:
            links[key] = hits[0]
    return {k:v for k,v in links.items() if votes[v]==1}


def _supported(row, rects, disputes, end):
    """Require one observed, aligned product path, with no relinking or gaps."""
    first = _tick(row["points"][0][0])
    count = end-first+1
    if count<=0 or len(row["points"])<count:
        return False
    for i in range(count):
        n = first+i
        p = row["points"][i]
        obs = row["observations"][i]
        if (_tick(p[0])!=n or not obs["observed"] or obs["hand"] is None
                or obs["relink"] or n not in rects or n in disputes
                or iou(as_size(p[1:5]),as_size(rects[n]))<.30):
            return False
    return True


def _lift(row, shelves):
    """Return the tick of a witnessed departure, including two held clear boxes."""
    source = row["pickup"]["source"]
    obs = row["observations"]
    if obs[0].get("target")!=source:
        return None
    confirm = row["pickup"]["confirmed_at"]
    clear = 0
    for o,p in zip(obs,row["points"],strict=True):
        if o.get("hand") is not True or o["t"]>confirm+Placement.MAX_INTERVAL+1e-8:
            return None
        clear = clear+1 if _inside(p[1:5],shelves[source])<=.10 else 0
        if clear>=2 and o["t"]>=confirm:
            return _tick(o["t"])
    return None


def _through(flow):
    # The motion trigger can land between 10 Hz samples. Require the first
    # sample at or after it and all observations through the actual seed.
    return max(_tick(flow["seed_time"]),ceil(10*flow["proposal"]-1e-6))


def _returned(old, new, prior, current, shelves, conflicts, required):
    placed = old["placement"]
    if (old["product_id"]!=new["product_id"] or placed["kind"]!="shelf"
            or new["pickup"]["source"]!=placed["destination"]):
        return False
    origin = _lift(old,shelves)
    departure = _lift(new,shelves)
    if departure is None:
        return False
    end = max(departure,required)
    start = _tick(new["points"][0][0])
    release = _tick(placed["seconds"])
    if (origin is None or origin>=release or _tick(placed["confirmed_at"])>=start
            or not _supported(old,prior,conflicts,start-1)
            or not _supported(new,current,conflicts,end)
            or not _supported(new,prior,conflicts,end)):
        return False
    # P18 commits the shelf event once stable. R19 also checks *after* that
    # confirmation until hand contact resumes. A drift or occlusion vetoes reuse.
    anchor = _geometry(placed["box"])
    if _tick(old["points"][-1][0])!=start-1:
        return False
    tail = zip(old["observations"],old["points"],strict=True)
    for o,p in tail:
        if _tick(o["t"])<release:
            continue
        if o["target"]!=placed["destination"] or o["hand"] is not False:
            return False
        if not _still(anchor,p):
            return False
    return _still(anchor,new["points"][0])


def _still(anchor,p):
    here = _geometry(p[1:5])
    return _distance(anchor,here)<=Placement.REST_RADIUS+1e-8 and _scale(anchor,here)<=1.55


def reconcile(raw, zones, frames, *, source_sha256, stop=None):
    """Re-evaluate duplicate suppression on one bounded, synchronized segment.

    The digest binds the caller's source reference. Callers must separately
    verify the underlying file, calibration, uninterrupted scene and timestamps.
    Missing observations are gaps. There is no cross-view or cross-run join.
    """
    _cancel(stop)
    paths,rects,kept = _index(raw,source_sha256,stop)
    tracker = Tracker(tuple(islice(zones,65)))
    last = None
    for f in frames:
        _cancel(stop)
        tick = _tick(f.t)
        if f.cut is not False or (last is not None and tick!=last+1):
            raise ValueError("Camera cut or missing frame. Use a new segment")
        last = tick
        blocked = ((0.,0.,1.,1.),) if f.blocked is None or f.mobile is None else f.blocked
        tracker.step(tick/10,f.products,() if f.mobile is None else f.mobile,blocked=blocked)
    if last is None:
        raise ValueError("Empty observation session")
    episodes = {r["item_id"]:r for r in tracker.result()["tracks"]}
    links = _unique_links(paths,episodes,stop)
    # Check all existing retained tracks before accepting any new one.
    occupied = collisions([paths[k] for k in raw["retained"]])
    disputes = {r["item_id"]:{_tick(t) for t in r["disputes"]} for r in occupied}
    reasons = {k:"retained" if k in kept else "suppressed" for k in paths}
    proposals = {}
    for key,mark in raw["marks"].items():
        _cancel(stop)
        if key in kept or key not in links or len(mark["earlier"])!=1:
            continue
        parent, = mark["earlier"]
        if parent not in kept or parent not in links:
            continue
        old,new = episodes[links[parent]], episodes[links[key]]
        if (_tick(paths[parent]["seed_time"])<_tick(old["points"][0][0])
                or _through(paths[parent])>=_tick(new["points"][0][0])
                or not _returned(old,new,rects[parent],rects[key],tracker.shelves,
                                 disputes[parent],_through(paths[key]))):
            continue
        when = new["points"][0][0]
        if paths[key]["proposal"]<when or paths[key]["seed_time"]<when:
            continue
        proposals[key] = dict(parent=parent, start=when, product_id=new["product_id"],
                              previous=old["item_id"], episode=new["item_id"],
                              source=new["pickup"]["source"], returned_at=old["placement"]["confirmed_at"])
    # Competing candidates for one parent are never selected by input order.
    claims = Counter(rec["parent"] for rec in proposals.values())
    fresh = {k:r for k,r in proposals.items() if claims[r["parent"]]==1}
    ends = {r["parent"]:r["start"] for r in fresh.values()}
    result = []
    for key,row in paths.items():
        if key not in kept and key not in fresh:
            continue
        begin = fresh.get(key,{}).get("start",0)
        end = ends.get(key,float("inf"))
        if key in fresh:
            reasons[key] = "observed_repickup"
        points = [list(p) for p in row["points"] if begin<=p[0]<end]
        result.append(dict(row,points=points))
    result = collisions(result)
    # A new track may drift onto an existing product. Withhold such proposals.
    rejected = {row["item_id"] for row in result if row["disputes"] and row["item_id"] in fresh}
    while rejected:
        _cancel(stop)
        uncut = {fresh[k]["parent"] for k in rejected}
        result = collisions([paths[r["item_id"]] if r["item_id"] in uncut else r
                             for r in result if r["item_id"] not in rejected])
        for k in rejected:
            reasons[k] = "collision"
            del fresh[k]
        rejected = {r["item_id"] for r in result if r["disputes"] and r["item_id"] in fresh}
    removals = []
    for track in result:
        _cancel(stop)
        key = track["item_id"]
        if key not in links:
            continue
        row = episodes[links[key]]
        lift = _lift(row,tracker.shelves)
        occupied = {_tick(t) for t in track["disputes"]}
        for prev,event in zip(row["events"],row["events"][1:]):
            if (event["kind"]=="reopen" and prev["kind"] in {"cart","basket"}
                    and event["destination"]==prev["destination"] and lift is not None
                    and _tick(track["seed_time"])>=_tick(row["points"][0][0])
                    and max(lift,_through(track))<_tick(prev["seconds"])
                    and _supported(row,rects[key],occupied,_tick(event["confirmed_at"]))):
                removals.append(dict(flow=key,episode=row["item_id"],product_id=row["product_id"],
                                     kind=prev["kind"],destination=prev["destination"],
                                     deposited_at=prev["confirmed_at"],reopened_at=event["confirmed_at"]))
    return dict(version="0.19-repeat", source_sha256=source_sha256, tracks=result,
                retained=[r["item_id"] for r in result], fresh=fresh, decisions=reasons,
                removals=removals, research_only=True, commercial_release=False,
                alerts_enabled=False, staff=None)
