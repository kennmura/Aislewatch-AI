"""Check both fixed-ID return traces and every original pickup opportunity."""
from pathlib import Path
import sys
from aisle18 import measure as m
from aisle18.replay import RUNS,CASES,load,digest,write
from aisle19 import full,combine,support_score
from . import refresh


def evaluate(src):
    if load(src/"freeze.json")!=refresh.stamp():
        raise ValueError("Changed settings")
    pool,changes={},{}
    for k in CASES:
        orig=m.verified(full.HERE/"native",k)
        tracks=orig["tracks"]
        group=next(row for row in combine.routes(RUNS/"joint19"/"raw",k) if row[0]=="joint")
        pool[k]=[("J19",group[1],group[2]),("Q19",tracks,orig["times"])]
        current=m.verified(src,k)
        changes[k]={}
        for hz in refresh.RATES:
            method="refresh"+str(hz)
            rows=current["rates"][str(hz)]
            if current["samples"]!=CASES[k][0]*30:
                raise ValueError("Incomplete frames")
            new,changed,blocked=refresh.modify(tracks,rows)
            loss={}
            for a,b in zip(tracks,new,strict=True):
                if a["item_id"]!=b["item_id"] or set(a["disputes"])-set(b["disputes"]):
                    raise ValueError("Changed track assignments")
                remaining=lambda r:{round(p[0]*10) for p in r["points"] if p[1] is not None}
                if remaining(a)-remaining(b):
                    loss[a["item_id"]]=len(remaining(a)-remaining(b))
            changes[k][method]=dict(updated=changed,conflict_veto=blocked,lost_observations=loss)
            pool[k].append((method,new,orig["times"]))
    results,metrics=support_score.compare(pool)
    ref=set(metrics["cases"]["Q19"]["primary"])
    if len(ref)!=19:
        raise ValueError("Incorrect reference")
    metrics["from_Q19"]={key:dict(lost=sorted(ref-set(z["primary"])),gained=sorted(set(z["primary"])-ref))
                         for key,z in metrics["cases"].items()}
    metrics.update(changes=changes,input=digest(src/"predictions.json"),scorer=digest(Path(__file__)))
    return results,metrics


if __name__=="__main__":
    src,out=map(Path,sys.argv[1:])
    result,checks=evaluate(src)
    m.output(out,result)
    write(out/"sensitivity.json",checks)
    print(checks["from_Q19"])
    print(checks["changes"])
    for key,rows in checks["dense"].items():
        print(key,[(case,tr,detail["matches"],detail["total"],detail["destination"])
                   for case,tracks in rows.items() for tr,detail in tracks.items()])
