"""Audit the immutable numerical G1 rows. No media, outcome fields or labels."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
from .gate import Sample,assess
from .test_gate import cases

HERE=Path(__file__).resolve().parent
PATH29=HERE.parents[4]/"release/runs/path29"
OUT=HERE/"receipt.json"
FREEZE="a38b43f99e7c697d160526dea4075f0883fd98fe50e32771ea0e1b73e4a05114"
PATHS="f79c3ae71b6f231bc81a00107dcde00d933f7b94971fc71271d835cbbf63ca4b"
SOURCE="311e95d47dd3038b6a2bf6c03b2c67248fc3e9d9c533b0de91fec86caedd1264"
GEOMETRY="e020815e1c18ebac68dd5f1305b130b84e61dd9140d7c0548112bc51dec4e694"


def require(ok):
    if not ok:
        raise ValueError("Unexpected locked input or outcome")


def pinned(path,digest):
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==digest)
    return json.loads(raw)


def samples(p,indices):
    boxes=p["boxes"]
    require(len(boxes)==len(indices))
    # Stored xyxy boxes use the model's 320 by 200 grid. Do not synthesize
    # intermediate evidence, item identity, geometry, a hand state or confidence.
    rows=[]
    for frame,box in zip(indices,boxes):
        norm=None
        if box is not None:
            x,y,r,b=box
            require(0<=x<r<=320 and 0<=y<b<=200)
            norm=(x/320,y/200,r/320,b/200)
        rows.append(Sample(frame,frame/20,norm,observed=norm is not None,
                           conflict=True if p["shared"] is True or p["ambiguity"] is True else None))
    return rows


def audit():
    baseline=HERE.parent/"aisle16/placement16.py"
    require(sha256(baseline.read_bytes()).hexdigest()==GEOMETRY)
    meta=pinned(PATH29/"freeze.json",FREEZE)
    require(meta["qualified"] is False and meta["receipts"]["g1"]==PATHS and meta["inputs"]["g1"]==SOURCE)
    data=pinned(PATH29/"records/g1.json",PATHS)
    require(data["source"]==SOURCE and data["size"]==[640,480])
    indices=data["indices"][::5]
    require(indices==[0,14,28,41,55,69,83,96,110])
    arms={}
    totals=Counter()
    vetoes=Counter()
    for name,arm in data["arms"].items():
        checks=[]
        for path in arm["proposals"]:
            seq=samples(path,indices)
            disabled=assess(seq)
            require(disabled.reasons==("disabled",) and disabled.state=="unresolved")
            result=assess(seq,enabled=True)
            require({"gap","uncalibrated","identity","hand_unknown","release_unknown"}<=set(result.reasons))
            require(result.state=="unresolved" and not result.eligible_for_geometry_review)
            checks.append(result)
            vetoes.update(result.reasons)
            totals["visible_boxes"]+=sum(row.observed for row in seq)
            totals["missing_boxes"]+=sum(not row.observed for row in seq)
            totals["complete_flags"]+=int(path["full"] is True)
        ranks=arm["ranking"]
        require(set(ranks)=={"rule","B","C"})
        abstain=0
        for rank in ranks.values():
            i=rank["pick"]
            if i is None:
                abstain+=1
                result=assess([],enabled=True)
            else:
                require(type(i) is int and 0<=i<len(checks))
                result=checks[i]
            require(result.state=="unresolved" and not result.eligible_for_geometry_review)
        arms[name]=dict(paths=len(checks),unresolved=len(checks),ranking_empty=abstain)
        totals.update(paths=len(checks),ranking_slots=len(ranks),ranking_empty=abstain)
    require(totals["paths"]==57 and totals["ranking_slots"]==18 and totals["ranking_empty"]==5)
    passing=[]
    denied=0
    for name,rows,cal,expected in cases():
        result=assess(rows,cal,enabled=True)
        require(result.state=="unresolved" and result.destination==expected)
        require(result.eligible_for_geometry_review==(expected is not None))
        if expected is not None:
            passing.append(name)
        else:
            denied+=1
    return dict(development_only=True,default_enabled=False,qualified=False,staff_alerts=0,
                input_sha256=dict(numerical=PATHS,freeze=FREEZE,source=SOURCE,baseline=GEOMETRY),
                source_code={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))},
                G1=dict(counts=dict(totals),arms=arms,unresolved_paths=totals["paths"],
                        unresolved_slots=totals["ranking_slots"],eligible_for_geometry_review=0,
                        veto_counts=dict(vetoes)),
                isolated_geometry=dict(accepted_for_review_only=passing,denied=denied,closures=0))


if __name__=="__main__":
    result=audit()
    if sys.argv[1:]==["write"]:
        temp=OUT.with_suffix(".pending")
        require(not OUT.exists())
        with temp.open("x",encoding="utf-8") as f:
            json.dump(result,f,sort_keys=True,indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temp.rename(OUT)
    elif sys.argv[1:]!=["verify"]:
        raise ValueError("Expected write or verify")
    require(json.loads(OUT.read_bytes())==result)
    print(result["G1"],result["isolated_geometry"])
