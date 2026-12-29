"""Contrast-dependent anonymous code collisions. No external source parameter or operator state."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from hashlib import sha256
from math import hypot
import json
import sys
import cv2 as cv
import numpy as np
from exposure31 import exposure as e,study as trial
from route31 import replay as r,clips as c,batch
from edge import markers as m,vision as v

HERE=trial.HERE.parent/"conflict31"
FROZEN="cba941b629cf2d8ffd99c9acd40031c32a2ca7df614f295615c0d87d815792a9"
SCENES=("single","neighbor","shadow","copy","missing")
BANDS=(12,22,39)
METHODS=("raw","local","learned","guard")
COUNT=36

def load_model():
    p=trial.HERE/"frozen.json"
    if trial.digest(p)!=FROZEN:
        raise ValueError("Wrong model")
    x=json.loads(p.read_text())
    if x["inputs"][2]!=trial.digest(e.__file__):
        raise ValueError("Processor changed")
    return x["learned"]

def create(home,band,case):
    if band not in BANDS or case not in SCENES:
        raise ValueError("Unknown generated scene")
    rng=np.random.default_rng([663321,band,SCENES.index(case)])
    key=79+BANDS.index(band)
    g=cv.resize(rng.uniform(84,194,(18,32)).astype(np.uint8),(v.W,v.H),interpolation=cv.INTER_LINEAR)
    d=cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_100)
    markers={i:cv.aruco.generateImageMarker(d,i,36)>0 for i in (key,key+11)}
    def stamp(img,code,x,y,base,contrast):
        img[y-26:y+26,x-26:x+26]=base+contrast
        img[y-18:y+18,x-18:x+18]=base+contrast*markers[code]
    frames=[]
    for t in range(COUNT):
        gray=g.copy()
        u,w=c.ONE[min(t,len(c.ONE)-1)]
        x=int(u*v.W)+int(rng.integers(-2,3))
        y=int((w+.051)*v.H)+int(rng.integers(-1,2))
        if t!=12 or case!="missing":
            stamp(gray,key,x,y,34,174)
        if 10<=t<=14 and case in ("neighbor","shadow","copy"):
            code=key+11 if case=="neighbor" else key
            stamp(gray,code,415+3*t,270,39,174 if case=="copy" else band)
        gray=cv.GaussianBlur(gray,(5,5),.83)
        frames.append(gray.tobytes()+b"\x80"*(v.NBYTES-v.SIZE))
    path=home/"recording.mp4"
    v._encode(frames,path)
    return path


class Diagnostic:
    """Retain the multiplicity that the ordinary positions API intentionally hides."""
    def __init__(self,decoder):
        self.decoder=decoder
        self.repeated=set()

    def detectMarkers(self,pixels):
        result=self.decoder.detectMarkers(pixels)
        codes=result[1]
        self.repeated=set() if codes is None else {int(k) for k,n in Counter(codes.ravel()).items() if n>1}
        return result

def reconcile(selected,all_views,collisions):
    out=[]
    for k,x,y in selected:
        # The existing decoder requires a minimum 24-pixel edge. Centers more
        # than half that minimum apart cannot be used as a single witness here.
        if k in collisions or any(k==j and hypot((x-a)*v.W,(y-b)*v.H)>m.REST_PX
                                   for points in all_views for j,a,b in points):
            continue
        out.append((k,x,y))
    return out


class Reader:
    def __init__(self,method,selected):
        if method not in METHODS or selected not in e.NAMES:
            raise ValueError("Bad comparison")
        self.primary=method if method in ("raw","local") else selected
        self.guard=method=="guard"
        self.decode=m.Markers("tag_route",c.AREAS)
        self.spy=Diagnostic(self.decode.detector)
        self.decode.detector=self.spy
        self.events=batch.Observer(c.AREAS)
        self.notes=[]
        self.conflicts=[]
        self.veto=[]
        self.hash=sha256()

    def step(self,raw,t):
        self.hash.update(raw)
        views={}
        repeated=set()
        for profile in e.NAMES if self.guard else (self.primary,):
            views[profile]=self.decode.positions(e.transformed(raw,profile))
            repeated.update(self.spy.repeated)
        if repeated:
            self.conflicts.append(t)
        points=views[self.primary]
        if self.guard:
            kept=reconcile(points,views.values(),repeated)
            if kept!=points:
                self.veto.append(t)
            points=kept
        event=self.events.step(points,t)
        if event:
            self.notes.extend([[r["episode"],r["action"],r["zone"],r["tick"]] for r in event["observations"]])
        return event

    def finish(self):
        self.events.finish()
        self.decode.finish()

def run_case(home,model,band,case,clock):
    path=create(home,band,case)
    frames=list(v._frames(str(path),False,Event()))
    if len(frames)!=COUNT:
        raise ValueError("Short fixture")
    selected=e.predict(model,e.features(frames[:v.FPS]))
    row=dict(case=case,band=band,choice=selected,sha256=sha256(b"".join(frames)).hexdigest())
    for method in METHODS:
        start=perf_counter()
        reader=Reader(method,selected)
        for i,raw in enumerate(frames):
            reader.step(raw,i)
        reader.finish()
        if reader.hash.hexdigest()!=row["sha256"]:
            raise ValueError("Changed input")
        clock[method]+=perf_counter()-start
        row[method]=dict(notes=reader.notes,conflicts=reader.conflicts,veto=reader.veto,
            continuous=([n[:3] for n in reader.notes]==[[1,"shelf_exit",1],[1,"shelf_seen",2]]))
    start=perf_counter()
    book=r.Notebook()
    try:
        guard=Reader("guard",selected)
        v.run(str(path),False,c.AREAS,50,home/"review",Event(),lambda raw:None,
              book.submit,lambda status:None,cue_detector=guard)
        record=book.report()
        if (record["notes"]!=row["guard"]["notes"] or guard.hash.hexdigest()!=row["sha256"]
                or guard.veto!=row["guard"]["veto"] or not guard.events.ended):
            raise ValueError("Writer evidence disagrees")
        row["clips"]=record["clips"]
    finally:
        book.db.close()
    clock["writer"]+=perf_counter()-start
    return row

def study():
    model=load_model()
    rows=[]
    clock=Counter()
    for band in BANDS:
        for case in SCENES:
            with TemporaryDirectory() as tmp:
                r=run_case(Path(tmp),model,band,case,clock)
            print(case,band,r["choice"],[r[m]["continuous"] for m in METHODS],
                  r["guard"]["conflicts"],r["guard"]["veto"],flush=True)
            rows.append(r)
    if len(set(r["sha256"] for r in rows))!=len(rows):
        raise ValueError("Duplicate source")
    result={}
    for name in METHODS:
        count=lambda *scenes:sum(r[name]["continuous"] for r in rows if r["case"] in scenes)
        result[name]=dict(valid=count("single","neighbor"),false_link=count("copy","shadow","missing"),
                          indistinguishable_replacement=count("single"))
    print(result,clock,flush=True)
    return dict(controls=rows,generated=True,commercial=False,summary=result,
                code=trial.digest(__file__),model=FROZEN,plan=trial.digest(HERE/"PLAN.md")),clock

if __name__=="__main__":
    cv.setNumThreads(1)
    saved=HERE/"comparison.json"
    verify=sys.argv[1:]==["--verify"]
    if not verify and (sys.argv[1:] or saved.exists()):
        raise ValueError("Invalid command")
    data,clock=study()
    if verify:
        if data!=json.loads(saved.read_text()):
            raise ValueError("Changed result")
    else:
        with saved.open("x") as handle:
            json.dump(data,handle,indent=1)
        with (HERE/"timing.json").open("x") as handle:
            json.dump(dict(clock),handle,indent=1)
