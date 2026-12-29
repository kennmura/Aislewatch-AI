"""Evaluate sparse separation. Reuse fixed rest decisions, never the prior outcomes."""
import sys,time
from pathlib import Path
import cv2 as cv

from ..run import HOME,load,sha,save,check,freeze,sources,tail,CODES,READERS
from .paths import joined
from .test_paths import check_controls

BASE=HOME/"run1"
DEST=HOME/"run2"


def info():
    files=sorted(Path(__file__).parent.glob("*.py"))+[HOME/"PLAN2.md"]
    first=load(BASE/"committed.json")
    for name,digest in first["hashes"].items():
        check(sha(BASE/name)==digest)
    base=freeze()
    base["native"]=list(base["native"])
    check(base==load(BASE/"freeze.json"))
    return dict(original=sha(BASE/"committed.json"),files={p.name:sha(p) for p in files},
                commercial_metrics=None,development_only=True)


def predict():
    cv.setNumThreads(1)
    clips,boxes=sources()
    DEST.mkdir()
    save(DEST/"freeze.json",info())
    start=time.perf_counter()
    save(DEST/"controls.json",check_controls())
    for clip,digest in clips.items():
        t=time.perf_counter()
        frames=tail(clip,digest)
        old=load(BASE/f"{clip}.json")
        init,end=zip(*(r[clip] for r in boxes))
        rows={}
        for mode,seq,pair in zip(CODES,(frames,frames,frames[::-1],[frames[-1]]*len(frames)),
                                 (end,init,end,end)):
            rows[mode]=joined(seq,pair,old["rows"][mode])
        del seq,frames
        save(DEST/f"{clip}.json",dict(rows=rows,sha256=digest,seconds=time.perf_counter()-t))
        print("Processed",clip,flush=True)
    save(DEST/"committed.json",dict(seconds=time.perf_counter()-start,
                                  hashes={p.name:sha(p) for p in DEST.glob("*.json")}))


def comparison():
    clips,_=sources()
    check(info()==load(DEST/"freeze.json"))
    commit=load(DEST/"committed.json")
    check(set(commit["hashes"])=={"freeze.json","controls.json"}|{f"{k}.json" for k in clips})
    for name,digest in commit["hashes"].items():
        check(sha(DEST/name)==digest)
    data={k:load(DEST/f"{k}.json")["rows"] for k in clips}
    a,b=[load(p) for p in READERS]
    def marks(k):
        pair=[a[k]["released"],b[k]["released"]]
        return "positive" if pair==[True,True] else "negative" if pair==[False,False] else "unknown"
    def group(keys,mode):
        return dict(n=len(keys),**{metric:[k for k in keys if data[k][mode][metric]]
                                   for metric in ("path","signal","guarded","dual_guard")})
    controls=load(DEST/"controls.json")
    return dict(controls={m:[k for k,v in controls.items() if v[m]] for m in
                         ("dense","signal","guarded","dual_guard")},
                assisted={m:group(list(data),m) for m in CODES},
                comparison={label:group([k for k in clips if marks(k)==label],"observed")
                            for label in ("positive","negative","unknown")},
                committed=sha(DEST/"committed.json"),seconds=commit["seconds"],commercial_metrics=None)


if __name__=="__main__":
    if sys.argv[1:]==["predict"]:
        predict()
    elif sys.argv[1:]==["compare"]:
        result=comparison()
        save(DEST/"comparison.json",result)
        print(result)
    elif sys.argv[1:]==["verify"]:
        check(comparison()==load(DEST/"comparison.json"))
        print("Verified sparse comparison.")
    else:
        raise ValueError("predict, compare or verify")
