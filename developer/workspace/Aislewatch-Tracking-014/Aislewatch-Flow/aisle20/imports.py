"""I20. Full model compatibility lab on generated 10 to 60 s recordings only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import math,sys,time
import cv2 as cv
import numpy as np
from aisle18 import nano
from aisle18.replay import RUNS,STUDY,frames,memory,digest,load,write
from aisle19 import full,shape,quality
from storebox17 import doctor
from edge import vision
from . import fast


HERE=RUNS/"import20"
ZONES=[dict(id="display_a",kind="shelf",box=[.05,.08,.44,.34]),
       dict(id="display_b",kind="shelf",box=[.57,.08,.95,.34])]
SHOTS=[("shelf",10,30),("basket",10,30),("removal",60,30),("late",10,30),
       ("quiet",10,30),("other_rate",10,25),("short",9,30),("missing",10,30),("bad_zone",10,30)]


def legal_zones(zones):
    if not 1<=len(zones)<=5 or len({z["id"] for z in zones})!=len(zones):
        raise ValueError("SHELF_REGISTRATION")
    for i,z in enumerate(zones):
        l,t,r,b=z["box"]
        if z["kind"]!="shelf" or not z["id"] or not (0<=l<r<=1 and 0<=t<b<=1):
            raise ValueError("SHELF_REGISTRATION")
        if any(l<u and r>x and t<v and b>y for x,y,u,v in (row["box"] for row in zones[:i])):
            raise ValueError("SHELF_OVERLAP")
    return True


def validate_clock(pairs):
    n=0
    for t,dt in pairs:
        if (not math.isfinite(t) or not math.isfinite(dt) or abs(dt-1/30)>1e-6
                or abs(t-n/30)>1e-6):
            raise ValueError("TIMING_UNSUPPORTED")
        n+=1
    if not 300<=n<=1800 or n%30:
        raise ValueError("DURATION_UNSUPPORTED")
    return n//30


def fixture(root,script,duration,fps):
    target=root/"controlled.mp4"
    out=cv.VideoWriter(str(target),cv.CAP_FFMPEG,cv.VideoWriter_fourcc(*"mp4v"),fps,(480,320))
    if not out.isOpened():
        raise ValueError("NO_FIXTURE_ENCODER")
    rng=np.random.default_rng(661904)
    bg=rng.integers(44,56,(320,480,3),dtype=np.uint8)
    for z in ZONES:
        l,t,r,b=np.rint(np.array(z["box"])*[480,320,480,320]).astype(int)
        cv.rectangle(bg,(l,t),(r,b),(150,120,115),3)
        for x in range(l+8,r-20,30):
            cv.rectangle(bg,(x,34),(x+17,54),(110+x%80,80,44),-1)
    package=rng.integers(25,225,(26,23,3),dtype=np.uint8)
    cv.rectangle(package,(2,2),(21,10),(30,200,243),2)
    if script in ("basket","removal"):
        cv.rectangle(bg,(295,198),(404,296),(180,140,20),6)
    try:
        for i in range(duration*fps):
            frame=bg.copy()
            t=i/fps
            at=t-(9.55 if script=="late" else 2.)
            if script=="quiet":
                at=-2.
            dest=(350,75) if script not in ("basket","removal") else (350,244)
            keys=[0,.36,1.,2.,2.9,4.,5.,6.]
            xy=np.array([(129,75),(133,142),(212,212),(252,225),dest,dest,
                  (246,172) if script=="removal" else dest,(315,76) if script=="removal" else dest])
            x,y=[round(np.interp(at,keys,k)) for k in xy.T]
            if -.5<at<3.1 or (script=="removal" and 3.7<at<6.1):
                cv.line(frame,(235,320),(x+10,y+9),(75,110,158),14)
                cv.circle(frame,(x+9,y+7),11,(75,110,158),-1)
            frame[y-13:y+13,x-11:x+12]=package
            out.write(frame)
    finally:
        out.release()
    if script=="missing":
        partial=root/"dropped.mp4"
        doctor.execute(vision,vision.ffmpeg(),["-v","error","-n","-protocol_whitelist","file","-i",str(target),
            "-vf","select=not(eq(n\\,55))","-fps_mode","passthrough","-an","-threads","1",
            "-c:v","libx264","-preset","ultrafast",str(partial)],"Cannot create timing control")
        return partial
    return target


def init(models):
    shape.setup()
    fit,policy=shape.STUDY/"fit2",quality.STUDY/"fit"
    if load(policy/"freeze.json")!=quality.stamp(fit):
        raise ValueError("Policy changed")
    for p,h in load(policy/"manifest.json")["sha256"].items():
        if digest(policy/p)!=h:
            raise ValueError("Changed model")
    net,_,_=shape.restore(fit)
    if digest(STUDY/"fit"/"weights.npz")!="cf5c0539184e575a2a66d1cf6c003db1c3ff99402f7a65a9f40bb7ddcb413a0e":
        raise ValueError("Changed seeds")
    with np.load(STUDY/"fit"/"weights.npz",allow_pickle=False) as z:
        trees=z["patch"]
    with np.load(policy/"policy.npz",allow_pickle=False) as z:
        forest=dict(z)
    return nano.config(models,2),trees,net,forest,load(policy/"operating.json")["cut"]


def analyze(file,zones,params):
    start=time.perf_counter()
    original=digest(file)
    legal_zones(zones)
    duration=validate_clock((t,p) for t,im,p in frames(file,Event(),60,62))
    valid=time.perf_counter()
    def shared(*args):
        data,pool,_,_=fast.strong(*args)
        return data,pool
    with patch.object(full,"timing",shared):
        result=full.analyze(file,zones,duration,*params)
    if digest(file)!=original or result["source_sha256"]!=original:
        raise ValueError("MEDIA_CHANGED")
    if len(result["tracks"])!=len(result["times"]) or len(set(t["item_id"] for t in result["tracks"]))!=len(result["times"]):
        raise ValueError("TRACK_COUNT")
    return dict(source_sha256=original,clock_s=valid-start,inference_s=time.perf_counter()-valid,
            peak_bytes=memory(),observed_s=duration,times=result["times"],tracks=result["tracks"],
            status="offline_observations",placement=None,staff=None,commercial_release=False)


def stamp():
    return dict(engine=fast.stamp(),code=digest(Path(__file__)),plan=digest(HERE/"PLAN.md"),
                shots=[list(s) for s in SHOTS],shelves=ZONES,generated_only=True)


def run(models,out):
    params=init(models)
    frozen=stamp()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",frozen)
    names=[]
    for tag,duration,fps in SHOTS:
        with TemporaryDirectory() as tmp:
            file=fixture(Path(tmp),tag,duration,fps)
            try:
                data=analyze(file,[] if tag=="bad_zone" else ZONES,params)
            except (ValueError,vision.VisionError) as e:
                data=dict(source_sha256=digest(file),status="unavailable",reason=str(e)[:90],
                          commercial_release=False,staff=None,placement=None)
            write(out/(tag+".json"),data)
            names.append(tag)
            print(tag,data["status"],data.get("reason"),data.get("times"),data.get("inference_s"),flush=True)
    if stamp()!=frozen:
        raise ValueError("Changed inputs")
    nano.config(models,2)
    write(out/"predictions.json",{name:digest(out/(name+".json")) for name in names})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
