"""V20 comparison with the original Q19 geometry on all claims."""
import sys
from pathlib import Path
from aisle18 import measure as m
from aisle18.replay import RUNS,CASES,load,digest,write
from aisle19 import full,combine,support_score
from . import path


def evaluate(pred):
    if load(pred/"freeze.json")!=path.stamp():
        raise ValueError("Changed inputs")
    pool={}
    controls={}
    for k in CASES:
        jr=next(row for row in combine.routes(RUNS/"joint19"/"raw",k) if row[0]=="joint")
        base=m.verified(full.HERE/"native",k)
        record=m.verified(pred,k)
        expected=path.records(k)
        if {key:value for key,value in record.items() if key not in ("elapsed_s","peak_bytes")}!=expected:
            raise ValueError("Unverified route")
        pool[k]=[("J19",jr[1],jr[2]),("Q19",base["tracks"],base["times"])]
        for tag,info in record["arms"].items():
            pool[k].append((tag,info["tracks"],base["times"]))
            c=controls.setdefault(tag,dict(changes=0,switches=0,removed_jumps=0))
            for key in ("changes","switches"):
                c[key]+=sum(s[key] for s in info["decisions"].values())
            c["removed_jumps"]+=info["removed_jumps"]
    result,data=support_score.compare(pool)
    ref=set(data["cases"]["Q19"]["primary"])
    if len(ref)!=19:
        raise ValueError("Missing reference items")
    data.update(input=digest(pred/"predictions.json"),controls=controls,scorer=digest(Path(__file__)),
                from_Q19={k:dict(lost=sorted(ref-set(v["primary"])),gained=sorted(set(v["primary"])-ref))
                          for k,v in data["cases"].items()})
    return result,data


if __name__=="__main__":
    pred,out=map(Path,sys.argv[1:])
    result,info=evaluate(pred)
    m.output(out,result)
    write(out/"sensitivity.json",info)
    for name,d in info["controls"].items():
        print(name,d,info["from_Q19"][name],info["same_window"][name]["totals"])
        print([(k,item,row["matches"],round(row["destination"],3)) for k,t in info["dense"][name].items()
               for item,row in t.items()])
