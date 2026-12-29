"""Experimental item-label veto for P20. No live inputs, persistence or staff actions."""
from collections import Counter
from hashlib import sha256
from struct import pack

import numpy as np
from edge import markers
from aisle16.placement16 import Placement, _inside, _relative
from aisle18.placement import Tracker, _Exclusion
from aisle18.placement.frames import _limited
from aisle19 import repeat as r19
from aisle20 import placement as prior


def stream_digest():
    return sha256(b"P28 BGR frames v1\0")


def update_digest(stream, tick, bgr):
    """Digest decoded observations in capture order. Does not certify their provenance."""
    if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3
            or bgr.shape[2] != 3 or not bgr.flags.c_contiguous or
            not 32 <= bgr.shape[0] <= 2160 or not 32 <= bgr.shape[1] <= 4096):
        raise ValueError("Expected contiguous bounded BGR pixels")
    stream.update(pack(">QHH", tick, *bgr.shape[:2]))
    stream.update(memoryview(bgr).cast("B"))


def _inside_box(quad, box):
    l,t,r,b = box
    return all(l < x < r and t < y < b for x,y in quad)


def _touches(quad, box):
    l,t,r,b = box
    return max(quad[:,0]) >= l and min(quad[:,0]) <= r and max(quad[:,1]) >= t and min(quad[:,1]) <= b


def _read(detector, bgr):
    """Return all decoded footprints including unusable or duplicate observations."""
    corners, ids, _ = detector.detectMarkers(bgr)
    if ids is None:
        return []
    if len(corners) != len(ids) or len(ids) > 128:
        raise ValueError("Unusable marker batch")
    height, width = bgr.shape[:2]
    output = []
    for tag, obs in zip(ids.ravel(), corners, strict=True):
        quad = np.asarray(obs).reshape(4,2)
        if not np.isfinite(quad).all():
            raise ValueError("Invalid code geometry")
        lengths = np.linalg.norm(quad-np.roll(quad,1,axis=0), axis=1)
        ok = (0 <= tag < 100 and min(lengths) >= markers.MIN_EDGE and
              max(lengths) <= 2.25*min(lengths) and np.all(quad >= 2)
              and np.all(quad < (width-2,height-2)))
        output.append((int(tag),quad/(width,height),bool(ok)))
    return output


def _unique(frame, decoded):
    """A unit code must belong unambiguously to one observed product at this instant."""
    counts = Counter(code for code, _, _ in decoded)
    by_box = {}
    for obj in frame.products:
        hits = [(code,quad,ok) for code,quad,ok in decoded if _touches(quad,obj.box)]
        if len(hits) != 1:
            continue
        code,quad,ok = hits[0]
        if not ok or counts[code] != 1 or not _inside_box(quad,obj.box):
            continue
        if any(other is not obj and _touches(quad,other.box) for other in frame.products):
            continue
        by_box[obj.box] = (code,quad)
    return by_box


def _observe(frames, images, source_sha256, stop):
    by_tick, digest = {},stream_digest()
    _,_,detector = markers._engine()
    shape = None
    for obs,(seconds,image) in zip(frames,images,strict=True):
        r19._cancel(stop)
        tick = r19._tick(seconds)
        if tick != r19._tick(obs.t):
            raise ValueError("Clock disagreement")
        update_digest(digest, tick, image)
        if shape is not None and shape != image.shape:
            raise ValueError("Camera geometry changed")
        shape = image.shape
        by_tick[tick] = _unique(obs,_read(detector,image))
    if digest.hexdigest() != source_sha256:
        raise ValueError("Changed image sequence")
    return by_tick


def _check_episode(track, episode, frames, codes, parent_token, shelves, stop):
    """Return first unsupported sample, with no bridging by appearance or extrapolation."""
    owner = parent_token
    pts = {r19._tick(p[0]):p for p in track["points"]}
    disputes = {r19._tick(t) for t in track["disputes"]}
    for obs,p in zip(episode["observations"],episode["points"],strict=True):
        r19._cancel(stop)
        tick = r19._tick(p[0])
        other = pts.get(tick)
        seen = prior._visible(episode,tick,frames,shelves)
        if (seen is None or not obs["observed"] or obs["relink"] or obs["hand"] is None
                or tick in disputes or other is None or other[1] is None
                or other[-1] < Placement.MIN_CONFIDENCE):
            return owner,tick,"incomplete_product_evidence"
        box = seen.obj.box
        if any(_inside(box,_Exclusion(b)) > 0 for b in frames[tick].blocked):
            return owner,tick,"obstructed_unit"
        evidence = codes[tick].get(box)
        if evidence is None or not _inside_box(evidence[1],other[1:5]):
            return owner,tick,"no_unique_unit"
        code = evidence[0]
        if owner is not None and code != owner:
            return owner,tick,"changed_unit"
        owner = code
    return owner,None,None


def _terminal(episode, event, until, frames, shelves):
    """Keep a supported past placement, but withhold the current state on loss of evidence."""
    if event["kind"] == "reopen":
        return None
    start = r19._tick(event["confirmed_at"])
    anchor = None
    for tick in range(start,until+1):
        v = prior._visible(episode,tick,frames,shelves)
        if v is None or v.obj.hand is not False:
            return tick
        hits = [z for z in v.targets if _inside(v.obj.box,z)>0]
        if (len(hits) != 1 or hits[0].id != event["destination"] or hits[0].kind != event["kind"]
                or _inside(v.obj.box,hits[0]) < (.60 if event["kind"]=="shelf" else .85)-1e-8):
            return tick
        g = _relative(v.obj.box,hits[0])
        if anchor is None:
            anchor = g
        if not prior._same(anchor,g):
            return tick
    return None


def inspect(raw, zones, frames, images, *, source_sha256, stop=None):
    """Witness is a veto only. The caller supplies separate synchronized product/contact observations.

    images yields (seconds, decoded BGR) at 10 Hz. The D18-format source reference
    must bind this exact pixel sequence, never just a recording name. This adapter
    assumes one intact, uniquely assigned tag physically attached per unit.
    """
    r19._cancel(stop)
    zones, frames = _limited(zones),_limited(frames,512)
    for f in frames:
        if type(f.products) is not tuple or any(type(v) is not tuple for v in (f.mobile,f.blocked) if v is not None):
            raise ValueError("Need replayable materialized observation tuples")
    base = prior.inspect(raw,zones,frames,source_sha256=source_sha256,stop=stop)
    codes = _observe(frames,images,source_sha256,stop)
    tracker = Tracker(zones)
    evidence = {}
    for f in frames:
        r19._cancel(stop)
        t = r19._tick(f.t)
        evidence[t] = f
        unknown = f.blocked is None or f.mobile is None
        tracker.step(t/10,f.products,f.mobile or (),blocked=((0.,0.,1.,1.),) if unknown else f.blocked)
    episodes = {r["item_id"]:r for r in tracker.result()["tracks"]}
    joined = r19.reconcile(raw,zones,frames,source_sha256=source_sha256,stop=stop)
    links = r19._unique_links({r["item_id"]:r for r in raw["tracks"]},episodes,stop)
    paths = {r["item_id"]:r for r in joined["tracks"]}
    fresh = joined["fresh"]
    ends = {v["parent"]:r19._tick(v["start"])-1 for v in fresh.values()}
    outputs,tokens = {},{}
    recovered,removals = [],[]
    for key in sorted(base["flows"],key=lambda k:k in fresh):
        r19._cancel(stop)
        old = base["flows"][key]
        now = outputs[key] = dict(state="open",events=[],reason=old["reason"],unsupported_tick=None)
        if key not in links or not old["events"] and key not in fresh:
            continue
        token = None
        if key in fresh:
            parent = fresh[key]["parent"]
            if key not in base["recovered"] or outputs[parent]["state"] != "shelf" or parent not in tokens:
                now.update(reason="earlier_episode_withheld")
                continue
            token = tokens[parent]
        episode = episodes[links[key]]
        token,bad,why = _check_episode(paths[key],episode,evidence,codes,token,tracker.shelves,stop)
        if token is not None:
            tokens[key] = token
        if key in fresh:
            lift = r19._lift(episode,tracker.shelves)
            if lift is not None and (bad is None or bad > max(lift,r19._through(paths[key]))):
                recovered.append(key)
            else:
                outputs[parent].update(state="open",reason="uncertain_regrasp")
        for event in old["events"]:
            if bad is not None and r19._tick(event["confirmed_at"]) >= bad:
                break
            now["events"].append(dict(event))
            if event["kind"] == "reopen":
                removals.append(key)
        if bad is not None:
            now.update(reason=why,unsupported_tick=bad)
        elif now["events"] and old["state"] != "open":
            late = _terminal(episode,now["events"][-1],ends.get(key,max(evidence)),evidence,tracker.shelves)
            if late is not None:
                now.update(reason="late_uncertainty",unsupported_tick=late)
            else:
                now["state"] = old["state"]
    return dict(base,version="P28-optional-witness",flows=outputs,recovered=recovered,removals=removals)
