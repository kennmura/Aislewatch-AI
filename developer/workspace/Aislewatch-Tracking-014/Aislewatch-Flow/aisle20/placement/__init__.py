"""P20 vetoes on P18 and R19 observations. Offline development only."""
from dataclasses import dataclass

from aisle16.placement16 import Placement, _relative, _scale, _distance, _inside
from aisle17.journey import _similarity
from aisle18.placement import Tracker
from aisle18.placement.frames import _limited
from aisle19 import repeat as r19

CHECKS=frozenset(("appearance","motion","exclusive","continuity"))


@dataclass(frozen=True)
class _Visible:
    obj: object
    targets: tuple


def _same(a,b):
    return (_distance(a,b)<=Placement.REST_RADIUS+1e-8 and _scale(a,b)<=1.55)


def _visible(row,tick,frames,shelves):
    """Read the actual observation selected by P18. Never fill a projected box."""
    offset=tick-r19._tick(row["points"][0][0])
    if not 0<=offset<len(row["points"]) or tick not in frames:
        return None
    p=row["points"][offset]
    frame=frames[tick]
    if p[1] is None or r19._tick(p[0])!=tick or frame.blocked is None or frame.mobile is None:
        return None
    objects=[o for o in frame.products if o.box==tuple(p[1:5])]
    if len(objects)!=1:
        return None
    return _Visible(objects[0],(*shelves.values(),*frame.mobile))


def _confirm(row,event,frames,shelves,checks):
    """Require held, visibly free, then settled in the same destination frame."""
    first=r19._tick(row["points"][0][0])
    start,end=r19._tick(event["seconds"]),r19._tick(event["confirmed_at"])
    if (start<=first or (end-start)/10<Placement.REST_TIME or
            end-start+1<Placement.REST_FRAMES):
        return "insufficient_rest"
    origin=_visible(row,first,frames,shelves)
    if not origin:
        return "missing_source"
    previous=anchor=None
    for t in range(start-1,end+1):
        obj=_visible(row,t,frames,shelves)
        if obj is None or obj.obj.hand is not (t<start):
            return "hidden_separation"
        hits={z.id:z for z in obj.targets if _inside(obj.obj.box,z)>0}
        if event["destination"] not in hits or ("exclusive" in checks and len(hits)!=1):
            return "destination_conflict"
        zone=hits[event["destination"]]
        if zone.kind!=event["kind"]:
            return "destination_changed"
        relative=_relative(obj.obj.box,zone)
        if anchor is None:
            anchor=relative
        if "motion" in checks and not _same(anchor,relative):
            return "jump_at_release"
        if "appearance" in checks and (_similarity(origin.obj,obj.obj)<.87 or
                (previous is not None and _similarity(previous,obj.obj)<.90)):
            return "appearance_shift"
        previous=obj.obj
    return None


def _regrasp(old,new,source,frames,shelves,checks):
    """Veto an apparent second departure if the shelf object has changed."""
    last=old["placement"]
    if last["kind"]!="shelf" or last["destination"]!=source or old["product_id"]!=new["product_id"]:
        return "unconfirmed_origin"
    start=r19._tick(last["confirmed_at"])
    end=r19._tick(new["points"][0][0])
    lift=r19._lift(new,shelves)
    if lift is None:
        return "unobserved_departure"
    anchor=previous=None
    for t in range(start,lift+1):
        seen=_visible(old if t<end else new,t,frames,shelves)
        if seen is None or seen.obj.hand is not (t>=end):
            return "hidden_regrasp"
        if (t<=end and "exclusive" in checks and
                {z.id for z in seen.targets if _inside(seen.obj.box,z)>0}!={source}):
            return "contested_regrasp"
        if anchor is None:
            anchor=seen.obj
        if "appearance" in checks and (_similarity(anchor,seen.obj)<.87 or
                (previous is not None and _similarity(previous,seen.obj)<.90)):
            return "regrasp_shift"
        previous=seen.obj
    return None


def _withdraw(row,previous,event,frames,shelves,checks):
    start=r19._tick(previous["confirmed_at"])
    end=r19._tick(event["confirmed_at"])
    anchor=last=None
    for t in range(start,end+1):
        obj=_visible(row,t,frames,shelves)
        if obj is None:
            return "hidden_withdrawal"
        if anchor is None:
            anchor=obj.obj
        if "appearance" in checks and (_similarity(anchor,obj.obj)<.87 or
                (last is not None and _similarity(last,obj.obj)<.90)):
            return "withdrawal_shift"
        last=obj.obj
    return None


def _compare(raw,zones,frames,source_sha256,stop,checks):
    zones=_limited(zones)
    tracker=Tracker(zones)
    evidence={}
    budget=0
    def feed():
        nonlocal budget
        for sample in frames:
            r19._cancel(stop)
            if sample.cut is not False:
                raise ValueError("Changed scene")
            products=_limited(sample.products)
            mobile=None if sample.mobile is None else _limited(sample.mobile)
            blocked=None if sample.blocked is None else _limited(sample.blocked)
            t=r19._tick(sample.t)
            frame=r19.Frame(t/10,products,mobile,blocked)
            mask=((0.,0.,1.,1.),) if blocked is None or mobile is None else blocked
            tracker.step(frame.t,products,mobile or (),blocked=mask)
            budget+=sum(len(o.appearance) for o in products)
            if budget>8_000_000:
                raise OverflowError("Descriptor budget exceeded")
            evidence[t]=frame
            yield frame

    joined=r19.reconcile(raw,zones,feed(),source_sha256=source_sha256,stop=stop)
    r19._cancel(stop)
    episodes={r["item_id"]:r for r in tracker.result()["tracks"]}
    original={r["item_id"]:r for r in raw["tracks"]}
    links=r19._unique_links(original,episodes,stop)
    fresh=joined["fresh"]
    reports={}
    recovered=[]
    removals=[]
    # Evaluate original episodes first. A veto cannot create a second pickup.
    order=sorted(joined["tracks"],key=lambda r:r["item_id"] in fresh)
    for track in order:
        r19._cancel(stop)
        key=track["item_id"]
        row=episodes.get(links.get(key))
        events=[]
        report=reports[key]=dict(events=events,state="open",reason="no_supported_release")
        if row is None:
            report["reason"]="no_unique_link"
            continue
        if key in fresh:
            rec=fresh[key]
            old=episodes[rec["previous"]]
            if (reports[rec["parent"]]["state"]!="shelf" or links.get(rec["parent"])!=rec["previous"]
                    or row["item_id"]!=rec["episode"]):
                report["reason"]="previous_withheld"
                continue
            reason=_regrasp(old,row,rec["source"],evidence,tracker.shelves,checks)
            if reason:
                report["reason"]=reason
                reports[rec["parent"]].update(state="open",reason="uncertain_regrasp")
                continue
            recovered.append(key)
        first=r19._tick(row["points"][0][0])
        lift=r19._lift(row,tracker.shelves)
        if lift is None or r19._tick(track["seed_time"])<first:
            report["reason"]="unobserved_departure"
            continue
        rects={r19._tick(p[0]):p[1:5] for p in track["points"]
               if p[1] is not None and p[-1]>=Placement.MIN_CONFIDENCE}
        disputes={r19._tick(t) for t in track["disputes"]}
        for event in row["events"]:
            r19._cancel(stop)
            tick=r19._tick(event["confirmed_at"])
            if max(lift,r19._through(track))>=r19._tick(event["seconds"]):
                reason="late_or_unclear_departure"
            elif "continuity" in checks and not r19._supported(row,rects,disputes,tick):
                reason="interrupted_path"
            elif event["kind"]=="reopen":
                ok=any(m["flow"]==key and m["episode"]==row["item_id"] and
                       m["destination"]==event["destination"] and m["reopened_at"]==event["confirmed_at"]
                       for m in joined["removals"])
                if ok and report["state"] in ("basket","cart"):
                    reason=_withdraw(row,events[-1],event,evidence,tracker.shelves,checks)
                else:
                    reason="unconfirmed_removal"
            else:
                reason=_confirm(row,event,evidence,tracker.shelves,checks)
            if reason:
                report.update(reason=reason,state="open")
                break
            kind=event["kind"]
            events.append(dict(kind=kind,seconds=event["seconds"],confirmed_at=event["confirmed_at"],
                               destination=event["destination"],episode=row["item_id"]))
            report.update(reason="observed",state=kind if kind!="reopen" else "open")
            if kind=="reopen":
                removals.append(key)
    r19._cancel(stop)
    return dict(version="P20",research_only=True,commercial_release=False,alerts_enabled=False,
                staff=None,source_sha256=source_sha256,flows=reports,recovered=recovered,removals=removals)


def inspect(raw,zones,frames,*,source_sha256,stop=None):
    """Use one synchronized D18 record plus independently observed P18 merchandise."""
    return _compare(raw,zones,frames,source_sha256,stop,CHECKS)
