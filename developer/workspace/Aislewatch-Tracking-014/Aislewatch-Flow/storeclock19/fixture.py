"""Local generated input only. All timestamp data originates at a test-pattern producer."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from edge import vision
from storebox17.doctor import execute

N=16
PERIOD=200
W,H=160,90
SIZE=W*H*3//2


def pattern(n):
    return bytes([100+n])*(W*H)+bytes([128])*(W*H//2)


def produce():
    """Observe actual times of generation and local buffer handoff. No camera."""
    origin=time.monotonic_ns()
    samples=[]
    frames=[]
    for n in range(N):
        target=origin+n*PERIOD*1000000
        while (remaining:=target-time.monotonic_ns())>0:
            time.sleep(remaining/1e9)
        generated=time.monotonic_ns()-origin
        frame=pattern(n)
        frames.append(frame)
        received=time.monotonic_ns()-origin
        samples.append(dict(slot=n,generated_ns=generated,buffered_ns=received,
                            sha256=sha256(frame).hexdigest()))
    return samples,frames


def media(frames):
    """Preserve raw frame order and PTS. Explicit generated lossless Matroska only."""
    if frames!=[pattern(n) for n in range(N)]:
        raise ValueError("Unexpected local fixture")
    result={}
    exe=vision.ffmpeg()
    with TemporaryDirectory() as tmp:
        for name,transform in [("full","null"),("gap","select='not(eq(n,8))'"),
                               ("shift","setpts=PTS+5"),("drift","settb=expr=1/1000,setpts=N*220")]:
            path=Path(tmp)/(name+".mkv")
            execute(vision,exe,["-n","-v","error","-f","rawvideo","-pix_fmt","yuv420p",
                 "-s","160x90","-r","5","-i","pipe:0","-an","-vf",transform,
                 "-enc_time_base","1:1000","-fps_mode","passthrough","-c:v","ffv1","-threads","1",str(path)],
                 "Local lossless fixture generation failed.",b"".join(frames))
            table=execute(vision,exe,["-v","error","-xerror","-copyts","-protocol_whitelist","file",
                 "-f","matroska","-i",str(path),"-map","0:v:0","-an","-dn","-sn",
                 "-enc_time_base","demux","-fps_mode","passthrough","-c:v","rawvideo",
                 "-pix_fmt","yuv420p","-threads","1","-f","framehash","-hash","sha256","pipe:1"],
                 "Timestamp-preserving decode failed.")
            result[name]=table.decode("ascii")
            if name=="gap":
                previous=[sha256(p).hexdigest() for p in vision._frames(str(path),False,Event())]
                result["legacy_count"]=len(previous)
                result["legacy_repeat_slots"]=[n for n in range(1,len(previous))
                                                if previous[n]==previous[n-1]]
    return result
