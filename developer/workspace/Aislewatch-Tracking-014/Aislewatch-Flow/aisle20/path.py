"""V20. Globally supported refresh choices inside one fixed candidate."""
from pathlib import Path
import time,sys
from aisle16.follow import iou
from aisle18.replay import RUNS,CASES,write,digest,load,memory
from aisle18 import measure as m
from aisle19 import full,transport,track
from . import agreement,refresh


HERE=RUNS/"path20"
METHODS=("agreement","with_motion")


def overlap(a,b):
    if a is None or b is None or a[1] is None or b[1] is None:
        return 0.
    return iou(agreement.box(a),agreement.box(b))


def transition(prev,now,i,j):
    if i==j==0:
        return True
    if overlap(prev[i],now[j])<=0:
        return False
    if i==j:
        return True
    return max(overlap(prev[i],prev[j]),overlap(now[i],now[j]))>=.30


def chain(frames,method):
    if method not in METHODS:
        raise ValueError("Unknown path method")
    scores={0:0.}
    back=[]
    for t,points in enumerate(frames):
        pred={}
        fresh={}
        for j,p in enumerate(points):
            if j and p is None:
                continue
            support=sum(overlap(p,q) for q in points if q is not None)
            if not t:
                if j:
                    continue
                fresh[j]=support
                pred[j]=0
                continue
            prev=frames[t-1]
            choices=[]
            for i,prior in scores.items():
                if not transition(prev,points,i,j):
                    continue
                motion=overlap(prev[i],p) if method=="with_motion" else 0
                choices.append((prior+motion+support,-int(i!=j),-i))
            if choices:
                fresh[j],_,index=max(choices)
                pred[j]=-index
        back.append(pred)
        scores=fresh
    last=max(scores,key=lambda j:(scores[j],-j))
    order=[]
    for lookup in reversed(back):
        order.append(last)
        last=lookup[last]
    order.reverse()
    return [row[j] for row,j in zip(frames,order,strict=True)],order


def select(original,rates,method):
    if set(rates["10"])!=set(rates["30"]):
        raise ValueError("Rates disagree about IDs")
    prior=transport.pairs(original)
    result=list(original)
    decisions={}
    for i,tr in enumerate(original):
        key=tr["item_id"]
        if key not in rates["10"]:
            continue
        alt=[rates[h][key]["points"] for h in ("10","30")]
        if alt[0][0]!=alt[1][0] or alt[0][0] not in tr["points"]:
            raise ValueError("Unrelated refresh")
        occupied={}
        for j,other in enumerate(result):
            if i!=j:
                for p in other["points"]:
                    if p[1] is not None:
                        occupied.setdefault(p[0],[]).append(p)
        options=[{p[0]:p for p in v if p[1] is not None} for v in alt]
        frames=[]
        for p in tr["points"]:
            t=p[0]
            a,b=(d.get(t) for d in options)
            if p[1] is None or t in tr["disputes"] or a is None or b is None:
                a=b=None
            else:
                if any(overlap(q,a)>=.55 for q in occupied.get(t,[])):
                    a=None
                if any(overlap(q,b)>=.55 for q in occupied.get(t,[])):
                    b=None
            frames.append([p,a,b])
        pts,route=chain(frames,method)
        result[i]=dict(tr,points=pts)
        decisions[key]=dict(route=route,changes=sum(p!=q for p,q in zip(pts,tr["points"],strict=True)),
                            switches=sum(a!=b for a,b in zip(route,route[1:])))
    final=track.inclusive(result,original)
    if transport.pairs(final)-prior or agreement.jumps(final)-agreement.jumps(original):
        raise ValueError("New overlap or temporal discontinuity")
    return dict(tracks=final,decisions=decisions,
          removed_jumps=len(agreement.jumps(original)-agreement.jumps(final)))


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),
                origin=agreement.stamp(refresh.HERE/"pred"))


def records(k):
    original=m.verified(full.HERE/"native",k)
    rates=m.verified(refresh.HERE/"pred",k)["rates"]
    return dict(source_sha256=original["source_sha256"],research_only=True,
                commercial_release=False,staff=None,placement=None,
                arms={n:select(original["tracks"],rates,n) for n in METHODS})


def run(out):
    freeze=stamp()
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",freeze)
    for k in CASES:
        start=time.perf_counter()
        data=records(k)
        data.update(elapsed_s=time.perf_counter()-start,peak_bytes=memory())
        write(out/(k+".json"),data)
        print(k,data["elapsed_s"],data["peak_bytes"],flush=True)
    if stamp()!=freeze:
        raise ValueError("Changed material")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


if __name__=="__main__":
    run(Path(sys.argv[1]))
