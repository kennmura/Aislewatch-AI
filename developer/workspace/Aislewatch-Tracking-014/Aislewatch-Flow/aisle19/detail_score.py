"""Component attribution versus unchanged end-to-end source and reference frames."""
from pathlib import Path
import sys
from aisle18.replay import CASES,ROOT,STUDY,load,write,digest
from aisle18 import measure as m
from aisle17.temporal import operating_metrics
from . import detail,full,support_score,combine


def upstream(folder):
    if load(folder/"freeze.json")!=detail.stamp():
        raise ValueError("Modified control")
    windows = []
    for k,(end,suffix) in CASES.items():
        result = m.verified(folder,k)
        if result["samples"]!=int((end-.5)*15+.5):
            raise ValueError("Unexpected sample count")
        arms = result["proposals"]
        for arm,original in (("native","rerun"),("linear","reduced")):
            if arms[arm]!=m.verified(STUDY/original,k)["proposals"]:
                raise ValueError("Cannot reproduce control "+arm)
        for row in m.read(ROOT/(k+suffix)):
            a,b = float(row["start"]),float(row["end"])
            counts = {tag:sum(bool(e["temporal"]) and a<=e["seconds"]<b for e in proposals)
                      for tag,proposals in arms.items()}
            windows.append(dict(recording=k,case=row["case"],label=row["label"],counts=counts))
    if len(windows)!=51:
        raise ValueError("Missing windows")
    report = {}
    for subset in (*CASES,"pooled"):
        valid = [r for r in windows if r["label"] in ("yes","no") and
                 (r["recording"]==subset or subset=="pooled")]
        report[subset] = {n:operating_metrics([r["label"]=="yes" for r in valid],
                                     [r["counts"][n]>0 for r in valid]) for n in detail.STYLES}
    return dict(status="NO-GO",scope="F18 motion proposals before tracking or suppression",
                metrics=report,windows=windows,code=digest(Path(__file__)),receipt=digest(folder/"predictions.json"))


def evaluate(folder):
    if load(folder/"freeze.json")!=detail.stamp():
        raise ValueError("Stale direct experiment")
    pool = {}
    for k in CASES:
        joint = next(row for row in combine.routes(RUNS_JOINT,k) if row[0]=="joint")
        pool[k] = [("J19",joint[1],joint[2])]
        for name,path in (("native",full.HERE/"native"),("linear",full.HERE/"reduced"),("direct",folder)):
            data = m.verified(path,k)
            pool[k].append((name,data["tracks"],data["times"]))
    scores,details = support_score.compare(pool)
    details["input"] = digest(folder/"predictions.json")
    details["detail_code"] = digest(Path(__file__))
    return scores,details


RUNS_JOINT = STUDY.parent/"joint19"/"raw"


if __name__=="__main__":
    source,out = map(Path,sys.argv[2:])
    if sys.argv[1]=="flow":
        data = upstream(source)
        write(out,data)
        for k,metrics in data["metrics"]["pooled"].items():
            print(k,[metrics[v] for v in ("tp","fn","fp","tn")])
    elif sys.argv[1]=="direct":
        scores,details = evaluate(source)
        m.output(out,scores)
        write(out/"sensitivity.json",details)
        print(details["same_window"]["direct"])
    else:
        raise ValueError("Expected flow or direct")
