"""Q19 native vs degraded. Score after predictions have been written."""
from pathlib import Path
import sys
from aisle18 import measure as m
from aisle18.replay import digest,load,write,CASES,ROOT
from . import full,quality,shape,support,support_score,joint


def delivered(data):
    # Track IDs, observed times and boxes, including confidence, ownership and disputes.
    return [(r["item_id"],r["proposal"],r["seed_time"],r["points"],r["disputes"]) for r in data]


def score(path):
    fit,policy = shape.STUDY/"fit2",quality.STUDY/"fit"
    g,q = quality.STUDY/"inference",support.STUDY/"pred"
    pool = {}
    markers = {}
    for k in CASES:
        reference = list(support.variants(k,fit,policy,joint.STORAGE/"raw",g,q))
        pool[k] = [reference[0]]
        _,expected,times = next(s for s in reference if s[0]=="path_vote")
        for mode in ("native","reduced"):
            folder = path/mode
            if load(folder/"freeze.json")!=full.inventory(fit,policy,mode):
                raise ValueError("Unexpected source or configuration")
            result = m.verified(folder,k)
            if mode=="native" and (delivered(result["tracks"])!=delivered(expected)
                                   or times!=result["times"]):
                raise ValueError("Native reproduction mismatch "+k)
            markers[mode,k] = result["times"]
            pool[k].append((mode,result["tracks"],result["times"]))
    scores,details = support_score.compare(pool)
    timing = {}
    for mode in ("native","reduced"):
        per_item = []
        for k in CASES:
            tracks = {t["item_id"]:t for name,group,_ in pool[k] if name==mode for t in group}
            by_id = {r["case"]:r for r in m.read(ROOT/(k+"-items.csv"))}
            for row in scores["links"]:
                if row["variant"]!=mode or row["case"] not in by_id:
                    continue
                label = by_id[row["case"]]
                case = row["case"]
                same = case in details["cases"][mode]["primary"]
                matched = row["five_point"] and same
                event = tracks[row["candidate"]]["proposal"] if matched else None
                start = int(label["source_frame"])/30
                end = int(label["carry_frame"])/30
                per_item.append(dict(case=case,trigger=event,source=start,carry=end,
                         delay_s=event-start if matched else None,
                         by_carry=bool(matched and event<=end+1e-6)))
        if len(per_item)!=23:
            raise ValueError("Missing event")
        timing[mode] = dict(items=per_item,all_events=sum(len(markers[mode,k]) for k in CASES),
                     at_or_before_carry=sum(e["by_carry"] for e in per_item))
    details.update(timing=timing,reproduced=True,scorer=digest(Path(__file__)),
                   pins={name:digest(path/name/"predictions.json") for name in timing})
    return scores,details


def report(path,out):
    data,details = score(path)
    m.output(out,data)
    write(out/"sensitivity.json",details)
    for name in ("native","reduced"):
        print(name,details["same_window"][name],details["timing"][name]["at_or_before_carry"])


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
