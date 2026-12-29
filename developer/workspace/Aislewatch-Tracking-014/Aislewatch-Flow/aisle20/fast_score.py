"""Verify computation-only optimization against stored references, after replay."""
import sys
from pathlib import Path
from aisle18.replay import STUDY,CASES,load,digest,write
from aisle18 import measure as m
from aisle19 import full
from . import fast


def compare(folder):
    if (load(folder/"freeze.json")!=fast.stamp() or
        load(folder/"native"/"freeze.json")!=fast.stamp()["full"]):
        raise ValueError("Metadata mismatch")
    receipt=load(folder/"predictions.json")
    records={}
    for k in CASES:
        filename=folder/(k+"-strong.json")
        if digest(filename)!=receipt[k]:
            raise ValueError("Unverified tracking stage")
        observed=load(filename)
        parent=m.verified(STUDY/"rerun",k)
        reference=m.verified(STUDY/"compound",k)
        if (observed["source_sha256"]!=parent["source_sha256"] or
            observed["raw"]!=parent["tracks"] or observed["keep"]!=parent["retained"] or
            observed["base"]["marks"]!=parent["marks"] or
            observed["base"]["proposals"]!=parent["proposals"] or
            observed["base"]["tracks"]!=reference["tracks"]):
            raise ValueError("Strong stage mismatch "+k)
        new=m.verified(folder/"native",k)
        expected=m.verified(full.HERE/"native",k)
        if not fast.same_payload(new,expected):
            raise ValueError("Final payload changed "+k)
        records[k]=dict(replay_seconds=new["elapsed_s"],baseline_seconds=expected["elapsed_s"],
             first_pass_seconds=observed["elapsed_s"],peak_bytes=new["peak_bytes"],
             earlier_peak_bytes=expected["peak_bytes"],trajectory_replays_saved=observed["saved_replays"],
             tracks=len(new["tracks"]),observations=sum(len(r["points"]) for r in new["tracks"]),
             reference=digest(full.HERE/"native"/(k+".json")),replay=digest(folder/"native"/(k+".json")))
    totals={key:sum(r[key] for r in records.values()) for key in
            ("replay_seconds","baseline_seconds","trajectory_replays_saved","tracks","observations")}
    return dict(research_only=True,commercial_release=False,live=False,code=digest(Path(__file__)),
                trials=records,totals=totals)


if __name__=="__main__":
    src,out=map(Path,sys.argv[1:])
    result=compare(src)
    write(out,result)
    print(result["totals"])
