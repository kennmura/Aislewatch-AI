"""K19 same-window and reader sensitivity tests."""
from pathlib import Path
import sys
from aisle18 import measure as m,sensitivity
from aisle18.replay import write,digest,CASES,ROOT
from . import transport,score


def evaluate(fit,policy,raw,folder,predictions):
    pool,revoked = {},{}
    for k in CASES:
        collection = list(transport.variants(k,fit,policy,raw,folder,predictions))
        pool[k] = [v[:3] for v in collection]
        revoked[k] = {v[0]:v[-1] for v in collection}
    labels = {k:m.read(ROOT/(k+"-items.csv")) for k in CASES}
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
                returns[name] = score.trace_coverage(rows,labels[k],m.read(ROOT/"merl1-trace.csv"))
    result = m.compute(lambda k:pool[k])
    baseline = set(hits["J19"]["primary"])
    if len(baseline)!=16 or len(hits["G19"]["primary"])!=17:
        raise ValueError("Prerequisite mismatch")
    summary = {}
    for name,items in hits.items():
        selected = set(items["primary"])
        summary[name] = dict(totals={k:len(v) for k,v in items.items()},
                             lost=sorted(baseline-selected),gained=sorted(selected-baseline))
    return result,dict(denominator=23,same_window=summary,cases=hits,revoked=revoked,dense=returns,
          status="NO-GO",code=digest(Path(__file__)),inputs=digest(predictions/"predictions.json"),
          independent_test=False,staff=None,placement=None)


def report(fit,policy,raw,folder,predictions,out):
    results,checks = evaluate(fit,policy,raw,folder,predictions)
    m.output(out,results)
    write(out/"sensitivity.json",checks)
    print(checks["same_window"],checks["revoked"])


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
