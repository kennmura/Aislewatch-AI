"""Generated observation and marker fixtures only. Never read a supplied video."""
from dataclasses import replace
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from copy import deepcopy
from collections import Counter
import platform
import json
import sys

import cv2 as cv
import numpy as np
from edge import vision
from storebox17 import doctor
from storebox22.marker import draw
from aisle19.repeat.fixtures import raw, flow, path, stream, A, B
from aisle20.placement.fixtures import examples, trial, bin_at, Example
from aisle20.placement import inspect as baseline
from . import inspect,stream_digest,update_digest

W,H=960,540
SAMPLES=("same_shelf","different_shelf","moving_basket","moving_cart","return_regrasp",
         "withdraw_basket","withdraw_cart")
CHALLENGES=("clear","substitution","carry_swap","duplicate","missing","tiny","outside",
            "late_change","duplicate_label")


def withdrawal(kind):
    p=path([.13,.22,.33,.41,.46,.5,.51,.52,.53,.54,.55,.64,.73,.82,.84,.84,.84,.84,.84,.84],
           held=set(range(6))|set(range(11,15)))
    mobile=[bin_at(x,kind=kind) for x in [.5]*6+[.51,.52,.53,.54,.55]+[.55]*9]
    return trial("withdraw_"+kind,kind,p,mobile=mobile)


def concurrent():
    p,q=path()[:14],path(y=.72,reverse=True)[:14]
    return Example("concurrent","shelf",raw(flow("a",p),flow("c",q)),(A,B),tuple(stream(p,q)))


def by_name():
    return {x.name:x for x in (*examples(),withdrawal("basket"),withdrawal("cart"),concurrent())}


def tape(case,fault):
    """Faults are applied to a physically drawn code only. Never change product observations."""
    first = case.data["tracks"][0]["points"]
    second = next((t["points"] for t in case.data["tracks"] if t["item_id"]=="c"),None)
    start = next((i for i,f in enumerate(case.frames) if f.products and f.products[0].hand is False),None)
    for n,p in enumerate(first):
        image=np.full((H,W,3),120,np.uint8)
        for z in (*case.zones[:2],*(case.frames[n].mobile or ())):
            l,t,r,b=z.box
            cv.rectangle(image,(round(l*W),round(t*H)),(round(r*W)-1,round(b*H)-1),(90,111,122),2)
        def at(q):
            return round(W*(q[1]+q[3])/2),round(H*(q[2]+q[4])/2)
        x,y=at(p)
        swap = ((fault=="substitution" and start is not None and n>=start)
                or (fault=="carry_swap" and n==4)
                or (fault=="late_change" and n>=len(first)-1)
                or (fault=="regrasp" and n>=14) or (fault=="withdraw" and n>=11))
        if fault=="duplicate" and n==4:
            draw(image,11,150,70,36)
        if fault=="outside" and n==4:
            x+=35
        if second:
            draw(image,47,*at(second[n]),36)
        if fault!="missing" or n!=4:
            draw(image,25 if swap else 11,x,y,18 if fault=="tiny" and n==4 else 36)
        # duplicate_label represents a physically different unit with the same transferred code.
        # By construction it has identical pixels to clear. These are paired counterexamples.
        yield n/10,image


def binding(case,images):
    raw_data=deepcopy(case.data)
    h=stream_digest()
    for seconds,frame in images:
        update_digest(h,round(seconds*10),frame)
    raw_data["source_sha256"]=h.hexdigest()
    return raw_data


def compressed(case,fault,codec):
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/"unit.mp4"
        writer=cv.VideoWriter(str(p),cv.CAP_FFMPEG,cv.VideoWriter_fourcc(*"mp4v"),10,(W,H))
        if not writer.isOpened():
            raise ValueError("Missing encoder")
        try:
            for _,frame in tape(case,fault):
                writer.write(frame)
        finally:
            writer.release()
        if codec=="h264":
            other=Path(tmp)/"compressed.mp4"
            doctor.execute(vision,vision.ffmpeg(),["-v","error","-n","-protocol_whitelist","file",
                "-i",str(p),"-an","-c:v","libx264","-threads","1","-preset","ultrafast",
                "-crf","23",str(other)],"Local encode failed")
            p=other
        elif codec!="mp4v":
            raise ValueError("Unknown codec")
        file_hash=sha256(p.read_bytes()).hexdigest()
        cap=cv.VideoCapture(str(p),cv.CAP_FFMPEG)
        frames=[]
        try:
            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                if (len(frames)>=len(case.frames) or frame.shape!=(H,W,3) or
                        abs(cap.get(cv.CAP_PROP_POS_MSEC)-len(frames)*100)>1e-4):
                    raise ValueError("Wrong decoded timeline")
                frames.append((len(frames)/10,frame))
        finally:
            cap.release()
        if len(frames)!=len(case.frames):
            raise ValueError("Incomplete video")
        return frames,file_hash


def condensed(result):
    return {k:dict(events=[e["kind"] for e in r["events"]],state=r["state"],reason=r["reason"],
                   first_unverified=r.get("unsupported_tick")) for k,r in result["flows"].items()}


def run(case,fault,codec):
    frames,encoded=compressed(case,fault,codec)
    data=binding(case,frames)
    sha=data["source_sha256"]
    before=perf_counter()
    a=baseline(data,case.zones,case.frames,source_sha256=sha)
    middle=perf_counter()
    b=inspect(data,case.zones,case.frames,frames,source_sha256=sha)
    after=perf_counter()
    if any(v["events"]!=a["flows"][k]["events"][:len(v["events"])] for k,v in b["flows"].items()):
        raise ValueError("Candidate invented an event")
    if set(b["recovered"])-set(a["recovered"]) or set(b["removals"])-set(a["removals"]):
        raise ValueError("Candidate invented regrasp or removal")
    # Proximity-only control. A visible code wholly inside a region at the last sample.
    from edge import markers
    from . import _read,_inside_box
    _,_,d=markers._engine()
    found=_read(d,frames[-1][1])
    locations=[z.id for z in (*case.zones[:2],*(case.frames[-1].mobile or ()))
               if any(ok and _inside_box(q,z.box) for _,q,ok in found)]
    return dict(scenario=case.name,fault=fault,codec=codec,source_sha256=sha,bytes_sha256=encoded,
                samples=len(frames),p20=condensed(a),p28=condensed(b),final_code_inside=locations,
                elapsed_ms=[round(1000*(middle-before),4),round(1000*(after-middle),4)])


def rows():
    cases=by_name()
    for e in examples():
        fault="substitution" if e.name=="no_observable_difference" else "clear"
        yield dict(run(e,fault,"mp4v"),group="p20",expected=e.expected)
    for n in SAMPLES:
        e=cases[n]
        for fault in CHALLENGES:
            yield dict(run(e,fault,"mp4v"),group="matrix")
    for codec in ("mp4v","h264"):
        for n,changes in (("return_regrasp",["regrasp"]),("withdraw_basket",["withdraw"]),
                          ("withdraw_cart",["withdraw"]),("concurrent",["clear","substitution","duplicate"])):
            for fault in changes:
                yield dict(run(cases[n],fault,codec),group="followup")
    for n in (*SAMPLES,"held_inside","bag_on_shelf"):
        for fault in ("clear","substitution"):
            yield dict(run(cases[n],fault,"h264"),group="compressed")


def summary(records):
    summary={}
    for group in ("p20","matrix","followup","compressed"):
        selected=[r for r in records if r["group"]==group]
        counts={}
        for method in ("p20","p28"):
            counter=Counter()
            for rec in selected:
                ev=rec[method]["a"]["events"]
                if group=="p20":
                    if rec["expected"]=="open":
                        counter["wrong_placements" if ev else "withheld"]+=1
                    else:
                        counter["supported" if ev and ev[0]==rec["expected"] else "missed"]+=1
                if group=="matrix":
                    counter[rec["fault"]+"_any_event"]+=bool(ev)
                    counter[rec["fault"]+"_final_closed"]+=rec[method]["a"]["state"]!="open"
            counts[method]=dict(counter)
        summary[group]=dict(count=len(selected),**counts)
    return summary


def fingerprint():
    app=Path(__file__).resolve().parents[1]
    names=["place28/__init__.py","place28/controls.py","place28/test_place.py","edge/markers.py",
           "aisle20/placement/__init__.py","aisle20/placement/fixtures.py","aisle19/repeat/__init__.py",
           "aisle19/repeat/fixtures.py","aisle18/placement/__init__.py","aisle16/placement16.py",
           "storebox22/marker.py","storebox17/doctor.py","aisle17/journey.py"]
    return {n:sha256((app/n).read_bytes()).hexdigest() for n in names}


def main(out):
    import psutil
    start=perf_counter()
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False)
    source=fingerprint()
    def record(name,contents):
        with (out/name).open("x",encoding="utf-8") as f:
            json.dump(contents,f,indent=2,sort_keys=True,allow_nan=False)
    record("freeze.json",dict(files=source,generated=True,release=False,
                              python=platform.python_version(),numpy=np.__version__,opencv=cv.__version__))
    records=[]
    with (out/"trials.jsonl").open("x",encoding="utf-8") as f:
        for row in rows():
            records.append(row)
            f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
            f.flush()
    if source!=fingerprint():
        raise ValueError("Code changed during comparison")
    process=psutil.Process().memory_info()
    results=summary(records)
    record("summary.json",dict(summary=results,generated=True,elapsed_s=perf_counter()-start,
          process_peak_bytes=getattr(process,"peak_wset",None),
          trials_sha256=sha256((out/"trials.jsonl").read_bytes()).hexdigest(),commercial_metrics=None))
    print(results)


if __name__=="__main__":
    main(Path(sys.argv[1]))
