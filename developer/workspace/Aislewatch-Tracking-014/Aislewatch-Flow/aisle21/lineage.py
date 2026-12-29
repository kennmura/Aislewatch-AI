"""Account for original, decoded and sampled slots separately. Only generated R21 clips."""
from fractions import Fraction
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import re
import sys
import cv2
from aisle18.replay import RUNS, digest, load, write
from storebox17 import doctor
from edge import vision
from . import fraction as f

HERE=RUNS/"lineage21"
OLD="4b795e90f9ded2fc8d0915731b812efe0c1204d0f224a7cf0761e39a03d9872a"
CONTROLS=f.RUNS_TO_CHECK+(("before",30,10),)


def parse(text,base,copy):
    """Require single-stream fixed no-B-frame H264 or YUV420p as generated."""
    lines=text.splitlines()
    for prefix,value in (("#tb",f"#tb 0: 1/{base*1000}"),
                         ("#codec_id","#codec_id 0: "+("h264" if copy else "rawvideo")),
                         ("#dimensions","#dimensions 0: 480x320"),
                         ("#hash","#hash: SHA256")):
        if [s for s in lines if s.startswith(prefix)]!=[value]:
            raise ValueError("Mismatched stream")
    rows=[]
    for s in lines:
        if s.startswith("#"):
            continue
        stream,dts,pts,dt,size,h=(x.strip() for x in s.split(","))
        if (stream!="0" or dts!=pts or int(pts)<0 or int(dt)<1 or int(size)<1
                or (not copy and int(size)!=230400) or not re.fullmatch("[0-9a-f]{64}",h)):
            raise ValueError("Invalid frame")
        if rows and sum(rows[-1])!=int(pts):
            raise ValueError("Unaccounted packet boundary")
        rows.append([int(pts),int(dt)])
    if not rows or len(rows)>3900:
        raise ValueError("Frame count")
    return rows


def inspect(path,base,copy):
    flags=["-c:v","copy"] if copy else ["-enc_time_base","demux","-fps_mode","passthrough",
           "-c:v","rawvideo","-pix_fmt","yuv420p","-threads","1"]
    cmd=["-v","error","-xerror","-copyts","-protocol_whitelist","file","-f","mov","-i",str(path),
         "-map","0:v:0","-an","-sn","-dn",*flags,"-f","framehash","-hash","sha256","pipe:1"]
    return parse(doctor.execute(vision,vision.ffmpeg(),cmd,"Packet check failed").decode("ascii"),base,copy)


def ticks(seconds,base):
    value=seconds*base*1000
    if not math.isfinite(value) or abs(value-round(value))>1e-5:
        raise ValueError("Off-clock timestamp")
    return round(value)


def all_grabs(path,base):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    result=[]
    try:
        if not cap.isOpened():
            raise ValueError("Native reader failed")
        while cap.grab():
            result.append(ticks(cap.get(cv2.CAP_PROP_POS_MSEC)/1000,base))
    finally:
        cap.release()
    return result


def audit(packets,decoded,grabs,sampled,base,seconds):
    """No time interpolation and no count from average FPS."""
    if not packets or packets!=decoded or grabs!=[v[0] for v in decoded]:
        raise ValueError("Readers disagree")
    if any(type(t)!=int or t<0 or t%1001 for t in grabs+sampled):
        raise ValueError("Unexpected clock")
    if grabs!=sorted(set(grabs)) or sampled!=sorted(set(sampled)) or set(sampled)-set(grabs):
        raise ValueError("Duplicated, reordered or missing source")
    if any(type(dt)!=int or dt<1 for _,dt in packets) or any(
            t+dt!=n for (t,dt),n in zip(packets,grabs[1:])):
        raise ValueError("Invalid native duration")
    native={t//1001 for t in grabs}
    expected=set(range(base*seconds))
    missing=sorted(expected-native)
    excess=sorted(native-expected)
    skipped=sorted(native-{t//1001 for t in sampled})
    variable=[[t//1001,dt] for t,dt in packets if dt!=1001]
    end=Fraction(sum(packets[-1]),base*1000)
    reason=None
    if missing:
        reason="MISSING_NATIVE"
    elif variable:
        reason="NONSTANDARD_PACKET_DURATION"
    elif not 10<=end<=60:
        reason="OUTSIDE_DURATION"
    elif excess or Fraction(grabs[-1],base*1000)>=int(end):
        reason="UNMODELED_TAIL"
    elif skipped:
        reason="SAMPLER_LOSS"
    return dict(native=len(native),sampled=len(sampled),missing=missing,skipped=skipped,
                excess=excess,changed_duration=variable,end_s=str(end),unavailable=reason)


def reference(tag,base):
    pred=f.HERE/("pred" if tag=="before" else "pred3")
    name=("shelf" if tag=="before" else tag)+str(base)
    rec=pred/(name+".json")
    if digest(rec)!=load(pred/"predictions.json")[name]:
        raise ValueError("Changed reference")
    return load(rec)


def score(data):
    if set(data)!={s+str(b) for s,b,d in CONTROLS}:
        raise ValueError("Incomplete or extra source")
    summaries={}
    for tag,b,sec in CONTROLS:
        key=tag+str(b)
        item=data[key]
        ref=reference(tag,b)
        if item["sha256"]!=ref["source"]:
            raise ValueError("Wrong bytes")
        sampled=[ticks(t,b) for t,dt in ref["clock"]]
        out=audit(item["packets"],item["decoded"],item["grabs"],sampled,b,sec)
        expected={"drop":"MISSING_NATIVE","before":"NONSTANDARD_PACKET_DURATION",
                  "tail":"UNMODELED_TAIL","over":"OUTSIDE_DURATION"}.get(tag)
        out["prior_reason"]=ref["observations"].get("reason")
        if out["unavailable"]!=expected or bool(expected)!=bool(out["prior_reason"]):
            raise ValueError("Incorrect admission "+key)
        if out["missing"]!=([74] if tag=="drop" else []):
            raise ValueError("Missing count changed")
        summaries[key]=out
    return dict(results=summaries,generated=True,commercial_release=False,
                code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),old=OLD)


def collect(target):
    old=f.HERE/"fixture_before.py"
    if digest(old)!=OLD:
        raise ValueError("Unknown fixture version")
    spec=spec_from_file_location("fraction_before",old)
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    target.mkdir(exist_ok=False)
    records={}
    for tag,b,sec in CONTROLS:
        key=tag+str(b)
        with TemporaryDirectory() as tmp:
            p=(mod.fixture(Path(tmp),"shelf",b,sec) if tag=="before" else f.fixture(Path(tmp),tag,b,sec))
            h=digest(p)
            if h!=reference(tag,b)["source"]:
                raise ValueError("Cannot recreate "+key)
            obj=dict(sha256=h,packets=inspect(p,b,True),decoded=inspect(p,b,False),grabs=all_grabs(p,b))
            if digest(p)!=h:
                raise ValueError("Source changed")
            write(target/(key+".json"),obj)
            records[key]=obj
            print(key,len(obj["packets"]),len(obj["decoded"]),len(obj["grabs"]),flush=True)
    summary=score(records)
    write(target/"summary.json",summary)
    for k,v in summary["results"].items():
        print(k,v,flush=True)


def verify(target):
    records={tag+str(b):load(target/(tag+str(b)+".json")) for tag,b,sec in CONTROLS}
    if score(records)!=load(target/"summary.json"):
        raise ValueError("Stored evidence changed")


if __name__=="__main__":
    collect(Path(sys.argv[1]))
