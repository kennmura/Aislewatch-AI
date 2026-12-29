"""Offline-only GR1 assisted endpoint audit. No pixel data leaves memory."""
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import cv2 as cv
import numpy as np

from .motion import paired, COUNT

KIT = Path(__file__).resolve().parents[5]
RUNS = KIT/"release/runs"
HOME = RUNS/"hand28"
MANIFEST = RUNS/"gr28/inputs.json"
READERS = [RUNS/f"label28{r}/labels.json" for r in "ab"]
FFMPEG = KIT.parents[1]/"bin/ffmpeg.exe"
PINS = {
    MANIFEST: "629CF0516282F68535895D8A048BB9C883A321EC0B6512DFECBF960758254953",
    READERS[0]: "33C79040D7CAC5AA986E7F9C4497C58FB4AF09E4076C5C1CD2B1CFBAF48E27E2",
    READERS[1]: "C4BCD100A5B59E40597F81E2EC364BC59F9F099BD60E9BB8D72D3E4919239E21",
    FFMPEG: "3256173F3F8BFFD7DF12227C68ADF68025EDB1832273A9530688A7BB1ED8EDEC",
}
CODES = ("observed","start_location","reverse","freeze")
TIMES = (120,800,1280,3)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(c):
    if not c:
        raise ValueError("Input or evidence mismatch")


def save(p, data):
    temp=p.with_suffix(".pending")
    with temp.open("x",encoding="utf-8") as f:
        json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    # Windows rename protects an existing checkpoint. Preserve all prior runs.
    if p.exists():
        raise FileExistsError(p.name)
    temp.rename(p)


def projected(rows):
    # No fields outside N and first/final coordinates are used by prediction.
    def project(v):
        check(v["N"]==TIMES[0] and len(v["boxes"])==5)
        return v["boxes"][0],v["boxes"][-1]
    return {k:project(v) for k,v in rows.items()}


def sources():
    check(all(sha(p)==digest.lower() for p,digest in PINS.items()))
    manifest=load(MANIFEST)
    check(manifest["split"]=="development_only")
    clips=manifest["sha256"]
    labels=[projected(load(p)) for p in READERS]
    check(len(clips)==11 and all(set(r)==set(clips) for r in labels))
    return clips,labels


def freeze():
    codepaths = sorted(Path(__file__).parent.glob("*.py"))+[HOME/"PLAN.md"]
    return dict(files={p.name:sha(p) for p in codepaths},python=platform.python_version(),
                numpy=np.__version__,opencv=cv.__version__,ffmpeg=sha(FFMPEG),
                manifest=sha(MANIFEST),labels=[sha(p) for p in READERS],
                window=COUNT,native=TIMES[1:3],development_only=True,commercial_metrics=None)


def tail(key,expected):
    check(key.isdecimal())
    path=Path.home()/"Downloads"/(key+".mp4")
    check(sha(path)==expected)
    args=[str(FFMPEG),"-nostdin","-v","error","-protocol_whitelist","file","-threads","1",
          "-i",str(path),"-an","-vf",f"select='gte(n,{TIMES[0]-COUNT})'","-fps_mode","passthrough",
          "-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
    res=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=45)
    check(res.returncode==0 and not res.stderr)
    return np.frombuffer(res.stdout,dtype=np.uint8).reshape((COUNT,*TIMES[1:]))


def run(directory):
    cv.setNumThreads(1)
    clips,labels=sources()
    directory.mkdir()
    save(directory/"freeze.json",freeze())
    start=time.perf_counter()
    for key,digest in clips.items():
        init,end=zip(*(r[key] for r in labels))
        t0=time.perf_counter()
        samples=tail(key,digest)
        t1=time.perf_counter()
        rows={}
        for mode,seq,boxes in (("observed",samples,end),("start_location",samples,init),
                             ("reverse",samples[::-1],end),("freeze",[samples[-1]]*COUNT,end)):
            before=time.perf_counter()
            rows[mode]=dict(paired(seq,boxes),seconds=time.perf_counter()-before)
        del seq,samples
        save(directory/(key+".json"),dict(id=key,sha256=digest,decode_seconds=t1-t0,rows=rows))
        print("Completed",key,flush=True)
    hashes={p.name:sha(p) for p in directory.glob("*.json")}
    save(directory/"committed.json",dict(hashes=hashes,seconds=time.perf_counter()-start))


def group(data):
    return dict(n=len(data),**{k:sum(int(v[k]) for v in data) for k in ("rest","withdrawal","signal")})


def summarize(directory):
    clips,_=sources()
    commit=load(directory/"committed.json")
    check({f"{k}.json" for k in clips}|{"freeze.json"}==set(commit["hashes"]))
    for name,digest in commit["hashes"].items():
        check(sha(directory/name)==digest)
    check(load(directory/"freeze.json")==json.loads(json.dumps(freeze())))
    data={}
    for k,digest in clips.items():
        row=load(directory/(k+".json"))
        check(k==row["id"] and row["sha256"]==digest and set(row["rows"])==set(CODES))
        data[k]=row["rows"]
    # This is the only stage allowed to compare with the rough judgments.
    a,b=[load(p) for p in READERS]
    split={k:("positive" if a[k]["released"] is True and b[k]["released"] is True else
              "negative" if a[k]["released"] is False and b[k]["released"] is False else "unknown")
           for k in clips}
    comparison={}
    for k in clips:
        item=data[k]["observed"]
        comparison[k]=dict(released=[a[k]["released"],b[k]["released"]],status=split[k],
                           outcome=[a[k]["outcome"],b[k]["outcome"]],
                           dual=[item[x] for x in ("rest","withdrawal","signal")],
                           failures=[v["reason"] for v in item["views"]])
    agreement={name:group([data[k]["observed"] for k in clips if split[k]==name])
               for name in ("positive","negative","unknown")}
    by_reader={}
    for i,r in enumerate((a,b)):
        by_reader[str(i)]={str(val):group([data[k]["observed"]["views"][i]
                                  for k in clips if r[k]["released"] is val])
                           for val in (True,False,None)}
    return dict(development_only=True,commercial_metrics=None,commit_sha256=sha(directory/"committed.json"),
                counts={mode:group([v[mode] for v in data.values()]) for mode in CODES},
                assisted_cases=comparison,by_reader=by_reader,agreement=agreement,
                timing=dict(total_seconds=commit["seconds"],
                            observed_seconds=sum(v["observed"]["seconds"] for v in data.values())))


if __name__=="__main__":
    if len(sys.argv)!=3 or not sys.argv[2].isdecimal():
        raise ValueError("expected predict, compare or verify and new numeric run ID")
    destination=HOME/("run"+sys.argv[2])
    if sys.argv[1]=="predict":
        run(destination)
    elif sys.argv[1]=="compare":
        result=summarize(destination)
        save(destination/"comparison.json",result)
        print(json.dumps(result,indent=2))
    elif sys.argv[1]=="verify":
        result=summarize(destination)
        check(load(destination/"comparison.json")==result)
        print("Recomputed comparison from committed assisted rows.",result["counts"])
    else:
        raise ValueError("bad mode")
