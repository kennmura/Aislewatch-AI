"""B19 compatibility, same-window scoring and sensitivity for all isolated arms."""
from pathlib import Path
import sys
from aisle18 import measure as m, sensitivity
from aisle18.replay import write, load, digest
from aisle18.verify import check
from aisle19 import boundary
from .isolate import additions, HERE, BASE, stamp


def variants(folder,key):
    rows = m.verified(BASE,key)["tracks"]
    proposal = [r["proposal"] for r in rows]
    yield "B19",boundary.exclusive(rows)[0],proposal
    for tag,extra,times in additions(folder,key):
        yield "B19_"+tag,boundary.exclusive(rows+extra)[0],proposal+times


def assess(folder):
    truth = {k:m.read(m.ROOT/(k+"-items.csv")) for k in m.CASES}
    known,_ = m.reviews(sum(truth.values(),[]))
    boxes = {"both":known}
    for reader in ("A","B"):
        rows = m.reading(m.read(m.LABELS/(reader+".csv")),set(known))
        boxes[reader] = {k:v for k,(_,v) in rows.items()}
    details = {}
    scenes = {k:list(variants(folder,k)) for k in m.CASES}
    for key,results in scenes.items():
        for tag,tracks,_ in results:
            group = details.setdefault(tag,{})
            for label,reader,limit,nearest in (("primary","both",.30,False),
                ("nearest","both",.30,True),("strict","both",.35,False),
                ("A","A",.30,False),("B","B",.30,False)):
                group.setdefault(label,[]).extend(
                    sensitivity.assess(truth[key],tracks,boxes[reader],limit,nearest))
    counts = {tag:{k:len(v) for k,v in rows.items()} for tag,rows in details.items()}
    return m.compute(lambda key:scenes[key]),dict(status="NO-GO",evidence="exposed staged",
            denominator=23,same_window=counts,details=details,reference=stamp(),
            code=digest(Path(__file__)),boundary=digest(Path(boundary.__file__)),
            plan=digest(HERE/"BOUNDARY-PLAN.md"),predictions=digest(folder/"predictions.json"))


def verify(folder,out):
    table,checks = assess(folder)
    check(out,table)
    if checks != load(out/"same-window.json"):
        raise ValueError("Changed sensitivity")
    for tag,results in checks["same_window"].items():
        print(tag,results)
    print("NO-GO. Offline development only.")


def score(folder,out):
    table,checks = assess(folder)
    m.output(out,table)
    write(out/"same-window.json",checks)
    verify(folder,out)


if __name__=="__main__":
    {"score":score,"verify":verify}[sys.argv[1]](*map(Path,sys.argv[2:]))
