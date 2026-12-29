"""Rebuild generated results only. Never discover inputs or save over original records."""
from pathlib import Path
import json
import sys
from route31.context import Context as Prior
from .context import Context
from .trial import MODES,series,v

HERE=Path(__file__).resolve().parents[5]/"release"/"runs"/"recovery31"


def saved():
    return tuple(json.loads((HERE/name).read_text(encoding="utf-8-sig"))
                 for name in ("primary.json","after.json"))


def require(flag,reason):
    if not flag:
        raise ValueError(reason)


def audit(before,after):
    require(set(before)==set(after)==set(MODES),"Missing scenario")
    for name in MODES:
        a,b=before[name],after[name]
        require(all(a[k]==b[k] for k in ("n","source","cancel","error","denied")),
                "Changed input or error")
        require(b["peak"]==min(b["n"],v.HISTORY) and b["files"]==len(b["clips"]),"Capture budget")
        original=before["eof"] if name=="read" else a
        require(len(original["clips"])==len(b["clips"]),"Changed cue count")
        for prev,row in zip(original["clips"],b["clips"],strict=True):
            require(row["decision"]==prev["decision"] and row["notes"]==prev["notes"],"Changed observation")
            ticks=[n[3] for n in row["notes"]]
            lo=max(0,min(ticks)-v.EVIDENCE_BEFORE)
            hi=max(ticks)+v.EVIDENCE_AFTER
            require(row["expected"]==[lo,hi] and row["aligned"] is True and row["growing"]==0
                    and row["decoded"]==row["declared"],"Inconsistent saved evidence")
            first,end=row["declared"]
            require(0<=first<=min(ticks)<=max(ticks)<=row["decision"]<end<=b["n"],
                    "Missing decision or future evidence")
            failed=(name=="commit" and row["decision"]==11) or (name=="encode" and hi>v.SHORT_WINDOW)
            if failed:
                require(row["status"]=="short_write" and row["declared"]==prev["declared"],
                        "Initial evidence changed after failure")
            else:
                status="window_complete" if b["n"]>=hi else "short_read" if b["error"] else "short_eof"
                require(row["status"]==status and row["declared"]==[lo,min(b["n"],hi)],
                        "Incorrect completeness")
    require(before["ordinary"]==after["ordinary"] and len(after["ordinary"]["clips"])==4,
            "Regression on ordinary data")
    require(after["cancel"]["cancel"] and not after["cancel"]["writes"] and
            not after["cancel"]["clips"],"Write after cancellation")
    require(after["read"]["error"] and not before["read"]["clips"] and
            after["read"]["clips"][0]["decoded"]==after["eof"]["clips"][0]["decoded"]==[179,232],
            "Last-frame event")
    require(after["commit"]["denied"]==1 and not before["commit"]["clips"][0]["aligned"]
            and after["commit"]["writes"]==before["commit"]["writes"]
            and before["encode"]==after["encode"],"Commit or write replay changed")
    require(after["mixed_short"]["clips"][-1]["status"]=="short_eof"
            and after["mixed_full"]["clips"][-1]["decoded"]==[0,41],"Mixed evidence")
    return sum(len(r["clips"]) for r in after.values())


def verify():
    old,new=saved()
    n=audit(old,new)
    require(series(Prior)==old,"Original replay changed")
    require(series(Context)==new,"Candidate replay changed")
    print("Generated only. Matched both replays,",len(MODES),"conditions,",n,"consistent clips. NO-GO.")


if __name__=="__main__":
    if sys.argv[1:]!=["--verify"]:
        raise ValueError("Use --verify on generated controls only")
    verify()
