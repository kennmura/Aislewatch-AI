"""Generated, local-only file and streaming branch parity. No device or server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from hashlib import sha256
from PIL import Image
import json,socket,sys,os,time
from edge import vision
from storebox17 import doctor
import numpy as np

HERE=Path(__file__).resolve().parents[5]/"release/runs/codec20"
PROFILES={
  "avc":(".mp4","640x360",25,["-c:v","libx264","-preset","ultrafast"]),
  "hevc":(".mp4","640x360",15,["-c:v","libx265","-preset","ultrafast","-x265-params","pools=none:frame-threads=1:log-level=error","-tag:v","hvc1"]),
  "mjpeg":(".avi","640x480",5,["-c:v","mjpeg","-q:v","4","-pix_fmt","yuvj420p"]),
  "ts":(".ts","480x360",10,["-c:v","libx264","-preset","ultrafast","-f","mpegts"])}
CASES=((10,3),(60,3),(10,8),(10,None))


def checksum(p):
    return sha256(p.read_bytes()).hexdigest()


def make(root,name,duration,peak):
    suffix,size,fps,opts=PROFILES[name]
    sample=root/("generated"+suffix)
    bg=np.full((90,160),40,np.uint8)
    for y in (22,50,78):
        bg[y:y+2,10:150]=185
        if y!=50:
            for x in range(12,140,18):
                bg[y-14:y,x:x+12]=95+x//2
    before=bg.copy()
    before[30:50,16:40]=220
    uv=bytes([128])*(160*90//2)
    at=(duration if peak is None else peak)*5
    payload=(before.tobytes()+uv)*at+(bg.tobytes()+uv)*(duration*5-at)
    doctor.execute(vision,vision.ffmpeg(),["-v","error","-n","-protocol_whitelist","pipe",
                  "-f","rawvideo","-pix_fmt","yuv420p","-s","160x90","-r","5","-i","pipe:0",
                  "-an","-filter_threads","1","-vf","scale="+size+",fps="+str(fps),
                  *opts,"-threads","1","-map_metadata","-1",str(sample)],"Fixture encoding failed",payload)
    return sample


def review(root,sample,streaming):
    decode=vision._frames
    updates=[]
    count=previews=0
    status=[]
    stop=Event()
    delivered=[]
    def local(source,live,cancel):
        nonlocal count
        if source!=str(sample) or live!=streaming or sample.parent!=root or cancel is not stop:
            raise ValueError("Unexpected source")
        for raw in decode(str(sample),False,stop):
            count+=1
            yield raw
    def preview(j):
        nonlocal previews
        if not j.startswith(b"\xff\xd8"):
            raise ValueError("Broken preview")
        previews+=1
    def evidence(e):
        n=doctor.decoded_count(vision,vision.ffmpeg(),e["clip"])
        if round(e["duration"]*vision.FPS)!=n:
            raise ValueError("Broken clip")
        return dict(start=e["clip_start"],duration=e["duration"],decoded=n)
    def initial(e):
        with Image.open(e["poster"]) as im:
            im.load()
            if im.format!="JPEG" or im.size!=(vision.W,vision.H):
                raise ValueError("Broken poster")
        delivered.append(dict(event=e["kind"],peak=e["offset"],extending=e.get("extending",False),
                              poster=checksum(e["poster"]),first=evidence(e)))
        def extension(new):
            updates.append(evidence(new))
            Path(new["clip"]).replace(e["clip"])
        return extension if streaming else None
    with patch.object(vision,"_frames",local):
        vision.run(str(sample),streaming,[0,0,1,1],50,root,stop,preview,initial,status.append)
    return dict(frames=count,previews=previews,status=status,events=delivered,extended=updates)


def issues(row):
    problems=[]
    if "error" in row:
        return [row["error"]]
    duration,peak=row["duration"],row["peak"]
    for key in ("file","stream"):
        details=row[key]
        if details["frames"]!=5*duration or details["previews"]!=duration:
            problems.append(key+" incomplete")
        if details["status"]!=["processing" if key=="file" else "online"]:
            problems.append(key+" status")
        if len(details["events"])!=int(peak is not None):
            problems.append(key+" count")
        for e in details["events"]:
            if e["event"]!="shelf_change" or abs(e["peak"]-peak)>.10:
                problems.append(key+" peak")
            if e["extending"] and not details["extended"]:
                problems.append(key+" unfinished extension")
            for blob in [e["first"],*details["extended"]]:
                if not blob["start"]<=e["peak"]<blob["start"]+blob["duration"]<=duration+1e-6:
                    problems.append(key+" bounds")
                if blob["decoded"]!=round(blob["duration"]*5):
                    problems.append(key+" length")
    if [e["poster"] for e in row["file"]["events"]]!=[e["poster"] for e in row["stream"]["events"]]:
        problems.append("poster mismatch")
    return problems


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    with patch.dict(os.environ,AISLEWATCH_POSE_MODEL="",AISLEWATCH_PHONE_ENABLED="0"), \
         patch.object(socket,"socket",side_effect=AssertionError("No network")):
        stamp=dict(code=checksum(Path(__file__)),protocol=checksum(HERE/"PLAN.md"),
                   ffmpeg=checksum(Path(vision.ffmpeg())),detector=checksum(Path(vision.__file__)),
                   generated_only=True,field=False,release=False)
        (out/"freeze.json").write_text(json.dumps(stamp,indent=2),encoding="utf8")
        for tag in PROFILES:
            for duration,peak in CASES:
                start=time.perf_counter()
                row=dict(profile=tag,duration=duration,peak=peak)
                with TemporaryDirectory() as tmp:
                    root=Path(tmp)
                    try:
                        sample=make(root,tag,duration,peak)
                        for kind in ["file","stream"]:
                            row[kind]=review(root,sample,kind=="stream")
                    except (ValueError,vision.VisionError,doctor.DiagnosticError,OSError) as exc:
                        row["error"]=type(exc).__name__+" "+str(exc).replace(str(root),"<temp>")[:120]
                row.update(issues=issues(row),elapsed_s=time.perf_counter()-start)
                with (out/(tag+"-"+str(duration)+"-"+str(peak)+".json")).open("x",encoding="utf8") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                print(tag,duration,peak,row["issues"],round(row["elapsed_s"],2),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
