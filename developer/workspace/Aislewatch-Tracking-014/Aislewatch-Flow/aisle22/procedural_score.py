"""Frozen primary, denser, and alternate-reader comparisons on previously assessed paths."""
from pathlib import Path
import sys
from aisle18.replay import CASES,ROOT,digest,load,write
from aisle18 import measure as m
from aisle19 import full,shape,quality,support,joint,dense,support_score as ref
from aisle20 import fast
from . import crossfit as exp


def continuity(arm,pool,rows,assigned):
    labels={k:m.read(ROOT/(k+"-items.csv")) for k in CASES}
    all_rows=sum(labels.values(),[])
    known,_=m.reviews(all_rows)
    expected,a,b,disputes=dense.extra_readings(all_rows,dense.STUDY)
    if disputes:
        raise ValueError("Unreconciled additional reference")
    extra={k:m.consensus(a[k],b[k],None)[1] for k in expected}
    result=[]
    for k in CASES:
        tracks={t["item_id"]:t for name,group,_ in pool[k] if name==arm for t in group}
        selection={r["case"]:r["candidate"] for r in rows
                   if r["variant"]==arm and r["file"]==k+".mp4" and r["five_point"]==1 and r["case"] in assigned}
        if len(set(selection.values()))!=len(selection):
            raise ValueError("Reused product")
        for r in labels[k]:
            case=r["case"]
            fixed=tracks[selection[case]] if case in selection else None
            checks={int(r[t+"_frame"]):dense.normalize(r,t) for t in ("source","carry")}
            checks.update({n:known[case,n] for _,n in m.midpoints(r)})
            test={n:extra[case,n] for _,n in dense.additional(r)}
            if set(test)&set(checks):
                raise ValueError("Duplicate check")
            fn=lambda n,box,nearest:dense.obs_at(fixed,n,box,nearest) if fixed else 0.
            pts=[dict(n=n,overlap=fn(n,box,False),nearest=fn(n,box,True),additional=n in test)
                 for n,box in sorted({**checks,**test}.items())]
            result.append(dict(case=case,candidate=selection.get(case),sampled=pts,
                 dense=all(val["overlap"]>=.30 for val in pts),nearest=all(val["nearest"]>=.30 for val in pts),
                 by_carry=bool(fixed and fixed["proposal"]<=int(r["carry_frame"])/30+1e-6)))
    if len(result)!=23 or sum(len(r["sampled"]) for r in result)!=205:
        raise ValueError("Incomplete additional checks")
    return dict(items=result,totals={field:sum(r[field] for r in result) for field in ("dense","nearest","by_carry")})


def evaluate(target):
    root=exp.p.HERE
    if load(target/"freeze.json")!=exp.stamp(root/"fit",root/"policy") or set(load(target/"predictions.json"))!=set(CASES):
        raise ValueError("Different experiment")
    pool={}
    perf={}
    for k in CASES:
        d=m.verified(target,k)
        perf[k]={"elapsed_s":d["elapsed_s"],"peak_bytes":d["peak_bytes"]}
        results=d["results"]
        if (list(results)!=list(exp.ARMS) or not fast.same_payload(results["original"],m.verified(full.HERE/"native",k))
            or d["commercial_release"] is not False):
            raise ValueError("Changed reference")
        j19=next(support.variants(k,shape.STUDY/"fit2",quality.STUDY/"fit",joint.STORAGE/"raw",
                                   quality.STUDY/"inference",support.STUDY/"pred"))
        pool[k]=[j19]
        for arm,data in results.items():
            if (data["placement"] is not None or data["staff"] is not None or data["commercial_release"] is not False
                   or data["source_sha256"]!=d["source_sha256"] or data["alerts"] is not False):
                raise ValueError("Unexpected decision")
            pool[k].append((arm,data["tracks"],data["times"]))
    data,detail=ref.compare(pool)
    table={}
    more={}
    base=set(detail["cases"]["original"]["primary"])
    if base!=set(load(full.HERE/"scores"/"sensitivity.json")["cases"]["native"]["primary"]):
        raise ValueError("Original changed")
    for name in exp.ARMS:
        assigned=set(detail["cases"][name]["primary"])
        more[name]=continuity(name,pool,data["links"],assigned)
        row,=[r for r in data["metrics"] if r["variant"]==name and r["subset"]=="pooled"]
        table[name]=dict(windows=[row[x] for x in ("tp","fn","fp","tn","unclear")],
            five=row["five"],aligned=detail["same_window"][name]["totals"],lost=sorted(base-assigned),
            gained=sorted(assigned-base),extra=more[name]["totals"])
    old=load(dense.STUDY/"dense.json")["totals"]
    if any(table["original"]["extra"][tag]!=old[tag] for tag in ("nearest","dense")):
        raise ValueError("Changed nearby observations")
    return data,dict(table=table,more=more,comparisons=detail,performance=perf,commercial_release=False,
                     source=digest(target/"predictions.json"),code=digest(Path(__file__)))


if __name__=="__main__":
    target,out=map(Path,sys.argv[1:])
    data,report=evaluate(target)
    m.output(out,data)
    write(out/"sensitivity.json",report)
    for k,v in report["table"].items():
        print(k,v)
