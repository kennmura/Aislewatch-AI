"""Recompute counts and verify saved code and trial digests. No inputs from cameras."""
import json
from hashlib import sha256
from pathlib import Path
from collections import Counter

from .controls import summary,fingerprint


def require(ok):
    if not ok:
        raise ValueError("P28 evidence mismatch")


def audit(root):
    check=fingerprint()
    d=root/"round1"
    cfg=json.loads((d/"freeze.json").read_text())
    require(cfg["files"]==check and cfg["generated"] is True and cfg["release"] is False)
    report=json.loads((d/"summary.json").read_text())
    raw=(d/"trials.jsonl").read_bytes()
    require(sha256(raw).hexdigest()==report["trials_sha256"])
    rows=[json.loads(row) for row in raw.decode("utf8").splitlines()]
    require(report["summary"]==summary(rows) and report["commercial_metrics"] is None)
    require(Counter(r["group"] for r in rows)==dict(p20=35,matrix=63,followup=12,compressed=18))
    require(len(set(r["source_sha256"] for r in rows))==64)
    require(sum(r["samples"] for r in rows)==2098)
    for row in rows:
        for key,res in row["p28"].items():
            require(res["events"]==row["p20"][key]["events"][:len(res["events"])])
    trial=[r for r in rows if r["group"]=="p20"]
    require(sum(bool(r["final_code_inside"]) for r in trial if r["expected"]=="open")==23)
    for method,expected in (("p20",1),("p28",0)):
        require(sum(bool(r[method]["a"]["events"]) for r in trial if r["expected"]=="open")==expected)
        require(sum(r[method]["a"]["events"][:1]==[r["expected"]] for r in trial)==8)
    matrix={(r["scenario"],r["fault"]):r for r in rows if r["group"]=="matrix"}
    require(len(matrix)==63)
    for (name,fault),r in matrix.items():
        a=r["p28"]["a"]
        if fault=="duplicate_label":
            original=matrix[(name,"clear")]
            require(original["source_sha256"]==r["source_sha256"] and original["p28"]==r["p28"] and a["events"])
        elif fault=="late_change":
            require(r["p28"].get("b",a)["state"]=="open")
        elif fault=="clear":
            require(r["p28"]==r["p20"])
        else:
            require(not a["events"] and a["state"]=="open")
    for result,count in (("stress",98),("size",56)):
        data=json.loads((root/(result+".json")).read_text())
        require(data["source"]==check and data["module"]==sha256(Path(__file__).with_name(result+".py").read_bytes()).hexdigest())
        require(len(data["rows"])==count and data["commercial_metrics"] is None)
        for setting,totals in data["summary"].items():
            for case in ("clear","carry_swap"):
                xs=[r for r in data["rows"] if r["setting"]==setting and r["fault"]==case]
                require(len(xs)==7 and sum(bool(x["events"]) for x in xs)==totals[case])
        print(result,data["summary"])
    print("Recomputed 128 engineering rows and 154 image variants. No commercial evidence.")


if __name__=="__main__":
    audit(Path(__file__).resolve().parents[5]/"release/runs/place28")
