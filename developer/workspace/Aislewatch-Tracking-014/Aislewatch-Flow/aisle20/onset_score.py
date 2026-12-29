"""Evaluate predeclared onset arms. Diagnostic substitutions and isolated additions only."""
import sys
from pathlib import Path
from aisle16.follow import iou
from aisle16.history import as_size
from aisle18.replay import RUNS,STUDY,CASES,load,write,digest
from aisle18 import measure as m
from aisle19 import boundary,transport,track,combine,support_score,full
from . import onset


def distinct(a,b):
    # A shared hand or simultaneous contact cannot establish a second product.
    boxes={round(p[0]*10):as_size(p[1:5]) for p in b["points"] if p[1] is not None}
    return all(n not in boxes or iou(as_size(p[1:5]),boxes[n])<.30
               for p in a["points"] if p[1] is not None and abs(p[0]-a["seed_time"])<=1.5
               for n in [round(p[0]*10)])


def emerging(row,sample,flag):
    if flag["carried_in"] or sample["y"]>sample["lip"]+sample["dy"]:
        return False
    seed=round(row["seed_time"]*10)
    pts={round(p[0]*10):p for p in row["points"] if p[1] is not None}
    if not all(i in pts for i in range(seed,seed+5)):
        return False
    center=lambda p:(p[2]+p[4])/2
    h=pts[seed][4]-pts[seed][2]
    return min(center(pts[i])-center(pts[seed]) for i in (seed+3,seed+4))>=.5*h


def guarded(original,new):
    # Original owners, past disputes and previously blocked observations survive.
    prior={r["item_id"]:r for r in original}
    time=lambda r:{p[0] for p in r["points"] if p[1] is not None}
    if len(prior)!=len(original):
        raise ValueError("Non-unique input")
    allowed=transport.pairs(original)
    selected=list(original)
    for idx,row in enumerate(original):
        key=row["item_id"]
        if key not in new:
            continue
        trial=selected.copy()
        trial[idx]=new[key]
        bounded,_=boundary.exclusive(trial)
        if (not transport.pairs(bounded)-allowed
            and all(time(bounded[i])==time(selected[i]) for i in range(len(trial)) if i!=idx)):
            selected=bounded
    return track.inclusive(selected,original)


def variants(k,pred):
    _,jr,jt=next(row for row in combine.routes(RUNS/"joint19"/"raw",k) if row[0]=="joint")
    yield "J19",jr,jt
    baseline=m.verified(full.HERE/"native",k)
    original=baseline["tracks"]
    yield "Q19",original,baseline["times"]
    saved=m.verified(pred,k)
    pending=m.verified(STUDY/"rerun",k)
    pool={r["item_id"]:r for r in saved["tracks"]}
    retained=set(pending["retained"])
    if retained!={r["item_id"] for r in original if r["item_id"].startswith("flow-")}:
        raise ValueError("Original suppression changed")
    for arm in onset.ARMS:
        names=saved["index"][arm]
        new={key:dict(pool[tag],item_id=key) for key,tag in names.items()}
        replaced=guarded(original,new)
        yield arm+"_replace",replaced,baseline["times"]
        rows=list(original)
        for key,tag in names.items():
            if key in retained:
                continue
            tr=new[key]
            sample=onset.choose(saved["series"][key],arm)
            if emerging(tr,sample,saved["flags"][tag]) and all(distinct(tr,r) for r in rows):
                test=rows+[tr]
                if not transport.pairs(test)-transport.pairs(rows):
                    rows=test
        yield arm+"_extend",rows,[r["proposal"] for r in rows]


def evaluate(pred):
    if load(pred/"freeze.json")!=onset.stamp():
        raise ValueError("Changed onset configuration")
    pool={k:list(variants(k,pred)) for k in CASES}
    results,info=support_score.compare(pool)
    info["input"]=digest(pred/"predictions.json")
    info["method"]=digest(Path(__file__))
    info["audit"]={}
    for k,arms in pool.items():
        ref={tr["item_id"]:tr for tr in arms[1][1]}
        for name,rows,times in arms:
            if len(rows)!=len(times) or len({r["item_id"] for r in rows})!=len(rows):
                raise ValueError("Inconsistent events")
            info["audit"].setdefault(k,{})[name]=dict(
                added=[r["item_id"] for r in rows if r["item_id"] not in ref],
                changed=[r["item_id"] for r in rows if r["item_id"] in ref and
                         ref[r["item_id"]]["points"]!=r["points"]],
                disputes=sum(len(set(r["disputes"])) for r in rows),
                gaps=sum(sum(p[1] is None for p in r["points"]) for r in rows))
    hits=set(info["cases"]["Q19"]["primary"])
    if len(hits)!=19:
        raise ValueError("Changed Q19 reference")
    info["compared_to_Q19"]={n:dict(lost=sorted(hits-set(v["primary"])),gained=sorted(set(v["primary"])-hits))
                             for n,v in info["cases"].items()}
    return results,info


if __name__=="__main__":
    source,destination=map(Path,sys.argv[1:])
    rows,details=evaluate(source)
    m.output(destination,rows)
    write(destination/"sensitivity.json",details)
    print(details["compared_to_Q19"])
    for key,methods in details["audit"].items():
        print(key,{n:(len(v["changed"]),v["added"],v["disputes"]) for n,v in methods.items()})
