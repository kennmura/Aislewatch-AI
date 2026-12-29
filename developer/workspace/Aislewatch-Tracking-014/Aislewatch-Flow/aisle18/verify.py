"""Read-only research integrity and arithmetic checks. Never opens store video."""
from pathlib import Path
import csv
from . import diagnostic,extend,flowlink,repeat,path,measure,placement,patchlink,vote,compound
from .placement import compare
from .measure import compute,load,read,STUDY,digest

GROUPS = [(path,"paths","path_scores"),(flowlink,"flowlink","flow_scores"),
          (repeat,"repeats","repeat_scores"),(extend,"history","history_scores"),
          (extend,"moving","moving_scores"),(diagnostic,"rerun","rerun_scores"),
          (diagnostic,"reduced","reduced_scores"),(patchlink,"patches","patch_scores"),
          (vote,"vote","vote_scores"),(compound,"compound","compound_scores")]


def check(folder,result):
    recorded = load(folder/"report.json")
    hashes = {k+".csv":digest(folder/(k+".csv")) for k in result}
    labels = {p.name:digest(p) for p in measure.LABELS.glob("*.csv")}
    if recorded!=dict(status="NO-GO",placement=None,staff=None,independent_test=False,
                      sha256=hashes,readings=labels,scorer=digest(Path(measure.__file__))):
        raise ValueError("Report inconsistency")
    for key,rows in result.items():
        if read(folder/(key+".csv"))!=[{k:str(v) for k,v in r.items()} for r in rows]:
            raise ValueError(f"Recalculation differs for {folder.name}/{key}")
    print("Recomputed",folder.name,len(result["windows"]),"window rows,",
          len(result["links"]),"item rows",flush=True)


def alignment(folder,variant,tracks):
    lookup = {(file,r["item_id"]):r for file,rows in tracks for r in rows}
    truth = {}
    for k in measure.CASES:
        for row in read(measure.ROOT/(k+"-items.csv")):
            truth[row["case"]] = row
    good = []
    for entry in read(folder/"links.csv"):
        if entry["variant"]!=variant or entry["five_point"]!="1":
            continue
        source = truth[entry["case"]]
        tr = lookup[source["file"],entry["candidate"]]
        if float(source["window_start_s"])<=tr["proposal"]<float(source["window_end_s"]):
            good.append(entry["case"])
    return good


def main():
    from . import sensitivity
    if sensitivity.compute()!=load(STUDY/"sensitivity.json"):
        raise ValueError("Sensitivity analysis mismatch")
    if load(Path(placement.__file__).parent/"paired.json")!=compare.report():
        raise ValueError("Placement evidence differs")
    check(STUDY/"scores",compute())
    direct = {}
    for engine,data,name in GROUPS:
        folder = STUDY/data
        table = compute(lambda k:engine.variants(folder,k))
        check(STUDY/name,table)
        for k in measure.CASES:
            for variant,rows,_ in engine.variants(folder,k):
                direct.setdefault(variant,[]).append((k+".mp4",rows))
        if engine in (repeat,extend,diagnostic,patchlink,vote,compound):
            for r in table["metrics"]:
                if r["subset"]=="pooled":
                    variant = r["variant"]
                    cases = alignment(STUDY/name,variant,direct[variant])
                    print(variant,"same-window and all five",len(cases),"out of",r["n"])
    for key in ("windows","links"):
        def selection(folder,variant):
            return [{k:v for k,v in r.items() if k!="variant"}
                    for r in read(STUDY/folder/(key+".csv")) if r["variant"]==variant]
        if selection("rerun_scores","rerun")!=selection("repeat_scores","repeat_both"):
            raise ValueError("Raw replay and stored comparison differ")
    print("D18 development predictions reproduced. NO-GO. No release decision.")


if __name__=="__main__":
    main()
