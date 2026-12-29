"""Associate synchronized product tracks for review. No identities or automatic closures.

Use the same physical shelf and destination names, clock and histogram bins in
every view. Camera-local IDs only address the original tracks. Caller supplies
pickup and last-observed time in seconds and marks contradictory local evidence
with blocked=True. The output omits pixel coordinates and colour histograms.
"""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite, sqrt

# Conservative engineering defaults for short imports at 5 samples per second.
# They have not been calibrated against independently labelled product journeys.
MAX_TRACKS_PER_VIEW = 64

def pilot_pair(a,b,*,clock_delta,common_shelves):
    """Geometry and timing audit only. A collision is never resolved by voting."""
    if abs(clock_delta)>.1 or not isfinite(clock_delta) or a.get("source") not in common_shelves:
        return None
    if a.get("source")!=b.get("source") or abs(a["start"]-b["start"]-clock_delta)>.5:
        return None
    if any(t.get("conflict") or not t.get("visible") for t in (a,b)):
        return None
    if not (a.get("geometry_id") and a["geometry_id"]==b.get("geometry_id")
            and a.get("unique") is True and b.get("unique") is True):
        return None
    dest=a.get("destination")
    if dest!=b.get("destination") or dest not in set(common_shelves)|{"basket","cart"}:
        return {"destination":None,"conflict":True}
    return {"destination":dest,"verified":False,"conflict":False}
MAX_START_DELTA = .8
MIN_OVERLAP = .2
POSSIBLE_MATCH = .86
STRONG_MATCH = .94


def _number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("Track measurements must be finite numbers.")
    try:
        if isfinite(x):
            return float(x)
    except OverflowError:
        pass
    raise ValueError("Track measurements must be finite numbers.")


def _signature(values):
    """Square roots of normalized bins, for the Bhattacharyya coefficient."""
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)) or len(values)>4096:
        raise ValueError("Supply a bounded list of histogram bins.")
    bins = [_number(v) for v in values]
    if any(v<0 for v in bins):
        raise ValueError("Histogram bins must be nonnegative.")
    total = sum(bins)
    if len(bins)<2 or not total or not isfinite(total):
        return ()
    root = tuple(sqrt(v/total) for v in bins)
    # A nearly uniform histogram cannot serve as a distinctive cue.
    return () if sum(root) >= .98*sqrt(len(root)) else root


@dataclass(frozen=True)
class _Track:
    camera: int
    key: int
    start: float
    end: float
    source: str
    state: str
    destination: str | None
    signature: tuple
    blocked: bool


def _tracks(views):
    if not isinstance(views,(list,tuple)) or not 1<=len(views)<=4:
        raise ValueError("Supply one to four synchronized views.")
    tracks = []
    for camera, rows in enumerate(views):
        if not isinstance(rows,(list,tuple)) or len(rows)>MAX_TRACKS_PER_VIEW:
            raise ValueError("Too many item tracks. Use a shorter interval.")
        used = set()
        for r in rows:
            if not isinstance(r,dict) or type(r.get("id")) is not int or r["id"] in used:
                raise ValueError("Use a unique integer track ID within each camera.")
            used.add(r["id"])
            start,end = _number(r.get("start")), _number(r.get("end"))
            source,state,dest = r.get("source"),r.get("state"),r.get("destination")
            blocked = r.get("blocked",False)
            if (end<start or type(blocked) is not bool or
                    not isinstance(source,str) or not source.strip() or
                    state not in ("shelf","basket","open") or
                    (state=="open" and dest is not None) or
                    (state!="open" and (not isinstance(dest,str) or not dest.strip()))):
                raise ValueError("Check track times, flags, source and destination.")
            tracks.append(_Track(camera,r["id"],start,end,source,state,dest,
                                 _signature(r.get("signature")), blocked))
    return sorted(tracks,key=lambda r:(r.camera,r.key))


def _similarity(a,b):
    if (a.camera==b.camera or a.source!=b.source or
            abs(a.start-b.start)>MAX_START_DELTA+1e-9 or
            min(a.end,b.end)-max(a.start,b.start)<MIN_OVERLAP-1e-9 or
            not a.signature or len(a.signature)!=len(b.signature)):
        return 0.
    return sum(x*y for x,y in zip(a.signature,b.signature))


def _groups(tracks):
    # Link all *possible* matches first so a nearly identical candidate can
    # veto an apparently perfect pairing. Never consume a track twice.
    graph = [{} for _ in tracks]
    for i,j in combinations(range(len(tracks)),2):
        score = _similarity(tracks[i],tracks[j])
        if score>=POSSIBLE_MATCH:
            graph[i][j] = graph[j][i] = score
    seen = set()
    for i in range(len(tracks)):
        if i in seen:
            continue
        component, todo = set(), [i]
        while todo:
            n = todo.pop()
            if n not in component:
                component.add(n)
                todo.extend(graph[n].keys()-component)
        seen.update(component)
        ids = sorted(component)
        # Every pair must be a strong match. Same-camera duplicates, weak
        # alternatives and A-B-C chains all prevent a complete match.
        if all(graph[j].get(k,0)>=STRONG_MATCH for j,k in combinations(ids,2)):
            yield [tracks[j] for j in ids], False
        else:
            for j in ids:
                yield [tracks[j]], True


def _suggest(group, ambiguous):
    placed = [r for r in group if r.state!="open"]
    options = {(r.state,r.destination) for r in placed}
    state, destination = "open", None
    if ambiguous:
        reason = "Uncertain product match across cameras. Review each pickup separately."
    elif any(r.blocked for r in group):
        reason = "A camera reported conflicting observations. Check the full path."
    elif len(options)>1 or any(r.state=="basket" and r.destination==r.source for r in placed):
        reason = "Conflicting destinations. Check the item and zone names."
    elif not placed:
        reason = "No placement observed. Keep the pickup open."
    elif max(r.end for r in group)>max(r.end for r in placed)+MAX_START_DELTA+1e-9:
        reason = "Another view continued tracking after the suggested placement."
    else:
        state, destination = placed[0].state, placed[0].destination
        if len(placed)>1:
            reason = "Views suggest the same destination. Verify the item and placement."
        elif len(group)>1:
            reason = "Only one linked view suggests a destination. Verify the full path."
        else:
            reason = "Single-view suggestion. Verify the item and placement."
    return dict(members=[[r.camera,r.key] for r in group], source=group[0].source,
                start=min(r.start for r in group),end=max(r.end for r in group),
                state=state,destination=destination,reason=reason,
                support=len(placed) if destination is not None else 0,
                verified=False,review_required=True)


def fuse(views):
    """Return review suggestions for lists of camera-local product tracks.

    Each member is [zero-based camera index, local track ID]. All tracks appear
    exactly once. If a join is ambiguous, each candidate remains open under its
    own ID. A missing histogram permits only a local, single-view suggestion.
    """
    tracks = _tracks(views)
    rows = [_suggest(group,ambiguous) for group,ambiguous in _groups(tracks)]
    return sorted(rows,key=lambda r:(r["start"],r["members"]))
