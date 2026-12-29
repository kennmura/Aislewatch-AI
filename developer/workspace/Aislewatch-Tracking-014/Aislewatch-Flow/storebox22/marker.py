"""Offline diagnostic of marker-only continuity. No evidence of hand release or closure."""
from collections import defaultdict
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,time
from threading import Event
import cv2 as cv
import numpy as np
from edge import markers,vision
from storebox17 import doctor
from hashlib import sha256

HERE=Path(__file__).resolve().parents[5]/"release/runs/marker22"
W,H,FPS=vision.W,vision.H,vision.FPS
ZONES=(.03,.06,.29,.38,.68,.06,.29,.38,.63,.57,.34,.38)
CASES=("same","different","basket","replacement","duplicate","missing","tiny","held","introduced","two",
       "two_smooth","jump")
CODECS=("mp4v","h264")
N=36


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def stamp():
    return dict(code=digest(Path(__file__)),reader=digest(Path(markers.__file__)),
                plan=digest(HERE/"PLAN.md"),cv=cv.__version__,zones=list(ZONES),fps=FPS,
                modes=list(CASES),encodings=list(CODECS),generated=True,commercial_release=False)


class Pairing:
    """Separate units even when two shelf crossings occur at the same timestamp."""
    def __init__(self,zones):
        self.routes=markers.Route(zones).areas
        self.last=-1
        self.active={}
        self.previous={}
        self.evidence=[]
        self.count=0

    def feed(self,positions,index):
        if type(index) is not int or index<0:
            raise ValueError("Invalid frame")
        positions=list(positions)
        if any(type(tag) is not int or not 0<=tag<100 or not (0<=x<=1 and 0<=y<=1)
               for tag,x,y in positions):
            raise ValueError("Invalid marker")
        if index!=self.last+1:
            self.active.clear()
            self.previous.clear()
        self.last=index
        seen=defaultdict(int)
        for item,x,y in positions:
            if type(item) is int and 0<=item<100 and 0<=x<=1 and 0<=y<=1:
                seen[item]+=1
        current={tag:(x,y) for tag,x,y in positions if seen[tag]==1}
        self.active={k:v for k,v in self.active.items() if k in current and k in self.previous
                     and dist(current[k],self.previous[k])<=.30}
        self.previous=current
        events=defaultdict(list)
        for area,crossing in enumerate(self.routes):
            for hit in crossing.matches(positions,index):
                events[hit["tag_id"]].append((area,hit["kind"]))
        for tag,items in events.items():
            lifts=[i for i,k in items if k=="item_removed"]
            arrivals=[i for i,k in items if k in ("item_returned","basket_transfer")]
            if seen[tag]!=1 or len(lifts)>1 or len(arrivals)>1:
                self.active.pop(tag,None)
                continue
            if lifts:
                self.active[tag]=(lifts[0],index)
                self.count+=1
            if arrivals and tag in self.active:
                origin,pickup=self.active.pop(tag)
                area=arrivals[0]
                kind="basket" if area==len(self.routes)-1 else "same" if origin==area else "different"
                self.evidence.append(dict(unit=tag,origin=origin,region=area,transition=kind,
                     prior_observation=pickup,latest_observation=index,physical_release=None,staff=None))
        return None


def draw(frame,tag,x,y,side):
    aruco=cv.aruco
    book=aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
    img=aruco.generateImageMarker(book,tag,side)
    tile=np.pad(img,side//6,constant_values=255)
    r=tile.shape[0]//2
    frame[y-r:y+r,x-r:x+r]=tile[:,:,None]


def make(root,label,encoding):
    base=root/"input.mp4"
    out=cv.VideoWriter(str(base),cv.CAP_FFMPEG,cv.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    if not out.isOpened():
        raise ValueError("Missing encoder")
    try:
        for n in range(N):
            frame=np.full((H,W,3),105,np.uint8)
            for i in range(0,len(ZONES),4):
                x,y,w,h=ZONES[i:i+4]
                cv.rectangle(frame,(round(x*W),round(y*H)),(round((x+w)*W),round((y+h)*H)),(145,132,120),2)
            dest=(117,86) if label=="same" else (512,267) if label in ("basket","held") else (526,86)
            start=(282,215) if label=="introduced" else (117,86)
            u,v=[np.interp(n,[0,5,12,16,27,35],coords) for coords in zip(start,start,(270,217),(352,226),dest,dest)]
            x,y=round(u),round(v)
            if label=="jump" and n==16:
                x,y=370,62
            if label=="held":
                cv.line(frame,(320,H),(x,y),(90,135,178),25)
            if label!="missing" or n!=15:
                draw(frame,32 if label=="replacement" and n>=15 else 11,x,y,18 if label=="tiny" else 48)
            if label=="duplicate" and 14<=n<=16:
                draw(frame,11,380,74,48)
            if label=="two":
                draw(frame,32,W-x,y+26 if n<10 or n>=24 else 76,48)
            if label=="two_smooth":
                draw(frame,32,W-x,round(np.interp(n,[0,5,12,16,27,35],[86,86,116,116,86,86])),48)
            out.write(frame)
    finally:
        out.release()
    if encoding=="mp4v":
        return base
    file=root/"compressed.mp4"
    doctor.execute(vision,vision.ffmpeg(),["-v","error","-n","-protocol_whitelist","file","-i",str(base),
        "-an","-c:v","libx264","-threads","1","-preset","ultrafast","-crf","23",str(file)],"Local encode failed")
    return file


def observe(path):
    original=markers.Markers("tag_route",ZONES)
    ledger=Pairing(ZONES)
    raw_count=[]
    events=[]
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            i=len(raw_count)
            if frame.shape!=(H,W,3) or abs(cap.get(cv.CAP_PROP_POS_MSEC)-i*1000/FPS)>1e-5:
                raise ValueError("Invalid recording")
            image=cv.cvtColor(frame,cv.COLOR_BGR2YUV_I420).tobytes()
            points=original.positions(image)
            raw_count.append(len(points))
            ledger.feed(points,i)
            hit=original.tracker.step(points,i)
            if hit:
                events.append([hit["tag_id"],hit["kind"],i])
    finally:
        cap.release()
    if len(raw_count)!=N:
        raise ValueError("Incomplete source")
    last=original.finish()
    if last:
        events.append([last["tag_id"],last["kind"],N])
    return dict(source=digest(path),visible=raw_count,boundary_observations=events,
                departures=ledger.count,candidates=ledger.evidence,placement=None,staff=None,release=False)


def run(out):
    start=time.perf_counter()
    cv.setNumThreads(1)
    receipt=stamp()
    out.mkdir(exist_ok=False)
    def write(name,value):
        with (out/(name+".json")).open("x",encoding="utf8") as f:
            json.dump(value,f,indent=2)
    write("freeze",receipt)
    files={}
    for codec in CODECS:
        for tag in CASES:
            key=codec+"_"+tag
            with TemporaryDirectory() as tmp:
                file=make(Path(tmp),tag,codec)
                obs=observe(file)
            write(key,obs)
            files[key]=digest(out/(key+".json"))
            print(key,sum(obs["visible"]),len(obs["boundary_observations"]),obs["departures"],
                [(r["unit"],r["transition"]) for r in obs["candidates"]],flush=True)
    if stamp()!=receipt:
        raise ValueError("Source drift")
    write("index",dict(files=files,elapsed_s=time.perf_counter()-start,generated=True))


if __name__=="__main__":
    run(Path(sys.argv[1]))
