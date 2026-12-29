"""Limit backward support at occupied regions. Never erase a later observed conflict."""
from aisle16.follow import iou
from aisle16.history import as_size
from aisle18.replay import collisions


def exclusive(rows):
    if len({t["item_id"] for t in rows})!=len(rows):
        raise ValueError("Duplicate item")
    active = {}
    for tr in rows:
        points = tr["points"]
        times = [p[0] for p in points]
        if times!=sorted(set(times)) or not any(p[0]==tr["seed_time"] and p[1]!=None for p in points):
            raise ValueError("Need a unique time series and observed seed")
        for p in points:
            if p[0]>=tr["seed_time"] and p[1] is not None:
                active.setdefault(p[0],[]).append((tr["item_id"],as_size(p[1:5])))
    out,cuts = [],[]
    for tr in rows:
        ps = tr["points"]
        start = 0
        for i in reversed(range(len(ps))):
            t,l,y,r,b,_ = ps[i]
            if t>=tr["seed_time"] or l is None:
                continue
            owners = [other for other,box in active.get(t,[]) if iou(box,as_size((l,y,r,b)))>=.55]
            if owners:
                start = i+1
                cuts.append(dict(new=tr["item_id"],existing=owners,time=t,removed=start))
                break
        out.append(dict(tr,points=ps[start:]))
    return collisions(out),cuts
