"""Fit, choose the fixed comparator, then evaluate the locked generated regression."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from collections import Counter
from . import exposure as e,fixtures as f
from aisle18.replay import memory
from route31.replay import HERE as prior
HERE=prior.parent/"exposure31"

def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()

def save(name,value,verify):
    destination=HERE/(name+".json")
    if verify:
        if json.loads(destination.read_text())!=value:
            raise ValueError("Changed "+name)
    else:
        with destination.open("x",encoding="ascii") as out:
            json.dump(value,out,indent=1,allow_nan=False)
    return digest(destination)

def study(verify):
    start=perf_counter()
    seen=set()
    tags=set()
    groups={}
    timing=Counter()
    def collect(role,model=None):
        rows=[]
        _,ids,levels=f.ROLES[role]
        if tags.intersection(ids):
            raise ValueError("Role overlap")
        tags.update(ids)
        for index in range(len(f.SCENES)*len(levels)):
            seq=f.sequence(role,index)
            if seq.digest in seen:
                raise ValueError("Duplicate recording")
            seen.add(seq.digest)
            t=perf_counter()
            x=e.features(seq.frames[:e.v.FPS]).tolist()
            row=dict(index=index,scene=seq.name,sha256=seq.digest,features=x)
            if model:
                row["selected"]=e.predict(model,x)
            timing["features"]+=perf_counter()-t
            for profile in e.NAMES:
                t=perf_counter()
                row[profile]=e.score(seq,profile)
                timing[profile]+=perf_counter()-t
            rows.append(row)
            if (index+1)%10==0:
                print(role,index+1,flush=True)
        groups[role]=rows
        return rows

    fit=collect("fit")
    model=e.fit(fit)
    for r in fit:
        r["selected"]=e.predict(model,r["features"])
    dev=collect("dev",model)
    fixed=e.best(dev)
    frozen=save("frozen",dict(inputs=[digest(x) for x in [HERE/"PLAN.md",__file__,e.__file__,f.__file__]],
        learned=model,fixed=fixed,roles={k:[r["sha256"] for r in rows] for k,rows in groups.items()}),verify)
    print("Locked",fixed,frozen,flush=True)
    collect("audit",model)
    summary={}
    for role,rows in groups.items():
        summary[role]={p:e.summarize(rows,p) for p in (*e.NAMES,"learned")}
        summary[role]["choices"]=dict(Counter(r["selected"] for r in rows))
        print(role,summary[role],flush=True)
    save("comparison",dict(frozen=frozen,groups=groups,summary=summary,generated=True,
           commercial=False,video_count=len(seen)),verify)
    cost=dict(seconds=perf_counter()-start,peak_bytes=memory(),timing=dict(timing))
    if not verify:
        save("cost",cost,False)
    print(cost,flush=True)

if __name__=="__main__":
    if sys.argv[1:] not in ([],["--verify"]):
        raise ValueError("Generated data only")
    if len(sys.argv)==1 and any((HERE/(p+".json")).exists() for p in ("frozen","comparison","cost")):
        raise ValueError("Saved run already exists")
    e.cv.setNumThreads(1)
    study(bool(sys.argv[1:]))
