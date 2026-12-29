"""A20. Retained paths, withheld switches and trace visibility on attempted refresh."""
from pathlib import Path
import sys,json
from aisle18 import measure as m
from aisle18.replay import RUNS,CASES,load,write,digest
from aisle19 import full,combine,support_score
from . import refresh,agreement


def evaluate(pred):
    src=refresh.HERE/"pred"
    if load(pred/"freeze.json")!=agreement.stamp(src):
        raise ValueError("Stale combinations")
    pool={}
    audit={}
    for k in CASES:
        _,jr,jt=next(r for r in combine.routes(RUNS/"joint19"/"raw",k) if r[0]=="joint")
        native=m.verified(full.HERE/"native",k)
        pool[k]=[("J19",jr,jt),("Q19",native["tracks"],native["times"])]
        rates=m.verified(src,k)["rates"]
        groups=m.verified(pred,k)["arms"]
        for name in agreement.METHODS:
            saved=groups[name]
            computed=agreement.modify(native["tracks"],rates,name)
            if json.loads(json.dumps(computed))!=saved:
                raise ValueError("Not reproducible")
            row=audit.setdefault(name,dict(changes=0,vetoes=0,new_jumps=0,lost_jumps=0))
            row["changes"]+=sum(map(len,saved["changes"].values()))
            for key in ("vetoes","new_jumps","lost_jumps"):
                row[key]+=len(saved[key])
            pool[k].append((name,saved["tracks"],native["times"]))
    result,info=support_score.compare(pool)
    ref=set(info["cases"]["Q19"]["primary"])
    if len(ref)!=19:
        raise ValueError("Changed controls")
    info.update(audit=audit,scorer=digest(Path(__file__)),input=digest(pred/"predictions.json"),
                from_Q19={key:dict(lost=sorted(ref-set(v["primary"])),gained=sorted(set(v["primary"])-ref))
                          for key,v in info["cases"].items()})
    return result,info


if __name__=="__main__":
    pred,out=map(Path,sys.argv[1:])
    result,info=evaluate(pred)
    m.output(out,result)
    write(out/"sensitivity.json",info)
    for method,fields in info["audit"].items():
        print(method,fields,info["from_Q19"][method])
        print([(case,key,t["matches"],round(t["destination"],3)) for case,rows in info["dense"][method].items()
               for key,t in rows.items()])
