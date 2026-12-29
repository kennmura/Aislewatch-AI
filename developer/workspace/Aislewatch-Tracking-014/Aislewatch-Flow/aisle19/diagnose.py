"""Additional aligned analysis on T19. No released metrics."""
from pathlib import Path
import sys
from aisle18 import sensitivity
from aisle18 import measure as m
from aisle18.replay import digest,write
from . import score,track


def evaluate(folder,fit,motions):
    pool = {k:list(track.variants(folder,k,fit,motions)) for k in m.CASES}
    labels = {k:m.read(m.ROOT/(k+"-items.csv")) for k in m.CASES}
    base,_ = m.reviews(sum(labels.values(),[]))
    boxes = {"primary":base,"nearest":base,"strict":base}
    for s in ("A","B"):
        rows = m.reading(m.read(m.LABELS/(s+".csv")),set(base))
        boxes[s] = {k:b for k,(_,b) in rows.items()}
    hits,returns = {},{}
    for k,groups in pool.items():
        for name,rows,times in groups:
            table = hits.setdefault(name,{tag:[] for tag in boxes})
            for tag,b in boxes.items():
                table[tag].extend(sensitivity.assess(labels[k],rows,b,.35 if tag=="strict" else .30,tag=="nearest"))
            if k=="merl1":
                returns[name] = score.trace_coverage(rows,labels[k],m.read(m.ROOT/"merl1-trace.csv"))
    if len(hits["B19"]["primary"])!=14:
        raise ValueError("B19 reproduction failed")
    result = m.compute(lambda k:pool[k])
    full = set(hits["B19"]["primary"])
    summary = {}
    for tag,choices in hits.items():
        selected = set(choices["primary"])
        summary[tag] = dict(totals={s:len(v) for s,v in choices.items()},
                            lost=sorted(full-selected),gained=sorted(selected-full))
    return result,dict(denominator=23,same_window=summary,cases=hits,dense=returns,
        status="NO-GO",code=digest(Path(__file__)),inputs=digest(folder/"predictions.json"),
        independent_test=False,staff=None,placement=None)


def report(folder,fit,motions,out):
    results,checks = evaluate(folder,fit,motions)
    m.output(out,results)
    write(out/"sensitivity.json",checks)
    for tag,scores in checks["same_window"].items():
        print(tag,scores)


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
