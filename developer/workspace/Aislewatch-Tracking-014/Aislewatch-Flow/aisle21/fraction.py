"""R21 source timestamps for generated rational-rate MP4 recordings only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fractions import Fraction
from bisect import bisect_left
from threading import Event
import sys,math
from aisle18.replay import RUNS,load,write,digest,frames
from aisle18 import nano
from aisle20 import cadence,imports,import_score
from storebox17 import doctor
from edge import vision


HERE=RUNS/"fraction21"
SOURCES=(24,30,60)
RUNS_TO_CHECK=(("shelf",24,10),("shelf",30,10),("shelf",60,10),("basket",30,20),
               ("quiet",30,10),("drop",30,10),("tail",30,10),("over",30,60))


def rate_for(value):
    for base in SOURCES:
        rate=Fraction(1000*base,1001)
        if abs(value-float(rate))<1e-8:
            return rate
    raise ValueError("RATE_UNSUPPORTED")


def recognize(pairs):
    count=0
    for t,dt in pairs:
        if not math.isfinite(dt) or not math.isfinite(t) or dt<=0:
            raise ValueError("TIMEBASE")
        if not count:
            rate=rate_for(1/dt)
        if abs(t-float(count/rate))>1e-6 or abs(dt-float(1/rate))>1e-8:
            raise ValueError("DISCONTINUITY")
        count+=1
    if not count or not 10<=count/rate<=60:
        raise ValueError("OUTSIDE_DURATION")
    end=int(count/rate)
    if (count-1)/rate>=end:
        raise ValueError("UNMODELED_TAIL")
    return float(rate),end


def targets(fps,duration,hz):
    if hz not in (10,15):
        raise ValueError("Invalid stage")
    rate=rate_for(fps)
    entries=[]
    for slot in range(15 if hz==15 else 0,30*duration,30//hz):
        time=Fraction(slot,30)
        i=math.ceil(time*rate-Fraction(1,2))
        entries.append([slot,i,float(i/rate),float(i/rate-time)])
    return entries


def validate(ledger,times,hz,duration):
    prev=-1
    slots=range(15 if hz==15 else 0,30*duration,30//hz)
    for point,slot in zip(ledger,slots,strict=True):
        t=slot/30
        idx=bisect_left(times,t)
        options=[i for i in (idx-1,idx) if 0<=i<len(times)]
        best=min(options,key=lambda i:(round(abs(times[i]-t),9),i))
        if (point[0]!=slot or point[1]!=best or best<=prev or abs(times[best]-point[2])>1e-8
                or abs(point[3]-(times[best]-t))>1e-8):
            raise ValueError("Unverified sampling")
        prev=best


def fixture(root,tag,base,seconds):
    raw=imports.fixture(root,tag,seconds,base)
    out=root/"source.mp4"
    transform="settb=1/"+str(base*1000)+",setpts=N*1001"
    if tag=="drop":
        transform+=",select=not(eq(n\\,74))"
    if tag=="tail":
        transform+=",tpad=stop=1:stop_mode=clone"
    doctor.execute(vision,vision.ffmpeg(),["-v","error","-n","-protocol_whitelist","file",
            "-i",str(raw),"-vf",transform,"-an","-threads","1","-enc_time_base","1:"+str(base*1000),
            "-fps_mode","passthrough","-c:v","libx264","-preset","ultrafast","-bf","0","-bsf:v","setts=duration=1001",
            "-video_track_timescale",str(base*1000),str(out)],"Rational fixture generation failed")
    return out


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),clock=cadence.stamp(),
                controls=[list(r) for r in RUNS_TO_CHECK],generated=True)


def record(video,params):
    timebase=[(t,dt) for t,_,dt in frames(video,Event(),60,65)]
    try:
        fps,end=recognize(timebase)
    except (ValueError,vision.VisionError) as exc:
        return dict(status="unavailable",reason=str(exc))
    with patch.object(cadence,"clock",recognize),patch.object(cadence,"grid",targets):
        data=cadence.evaluate(video,params)
    for hz in (10,15):
        validate(data["stage_clock"][str(hz)],[t for t,_ in timebase],hz,end)
    return data


def run(models,out):
    params=imports.init(models)
    before=stamp()
    out.mkdir(exist_ok=False,parents=True)
    write(out/"freeze.json",before)
    files={}
    for tag,base,seconds in RUNS_TO_CHECK:
        key=tag+str(base)
        with TemporaryDirectory() as tmp:
            video=fixture(Path(tmp),tag,base,seconds)
            clock=[]
            try:
                clock=[(t,dt) for t,_,dt in frames(video,Event(),60,65)]
                data=record(video,params)
            except (vision.VisionError,ValueError) as exc:
                data=dict(status="unavailable",reason=str(exc))
            row=dict(generated=True,source=digest(video),clock=clock,observations=data)
            write(out/(key+".json"),row)
            files[key]=digest(out/(key+".json"))
            print(key,len(clock),clock[0][1] if clock else None,clock[-1][0] if clock else None,
                  data.get("source_times"),data.get("reason"),flush=True)
    if before!=stamp():
        raise ValueError("Changed study")
    nano.config(models,2)
    write(out/"predictions.json",files)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
