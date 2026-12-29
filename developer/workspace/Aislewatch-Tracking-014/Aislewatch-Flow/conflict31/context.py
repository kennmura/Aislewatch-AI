"""Generated recordings only. Keep bounded context without deciding a pickup."""
from itertools import combinations
from collections import Counter
from math import hypot
import json,sys
from tempfile import TemporaryDirectory
from threading import Event
from pathlib import Path
from time import perf_counter
import numpy as np
from . import challenge as q
from edge import markers as m,vision as v

def separate(a,b):
    return hypot((a[0]-b[0])*v.W,(a[1]-b[1])*v.H)>m.REST_PX

class Detections(q.Diagnostic):
    def detectMarkers(self,image):
        boxes,codes,rejected=super().detectMarkers(image)
        self.conflicted=set()
        if self.repeated:
            for tag in self.repeated:
                pts=[]
                for quad,k in zip(boxes,codes.ravel()):
                    if k!=tag:
                        continue
                    p=quad.reshape(4,2)
                    edges=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
                    if (np.isfinite(p).all() and (p>=2).all() and (p<(v.W-2,v.H-2)).all()
                            and min(edges)>=m.MIN_EDGE and max(edges)<=2.25*min(edges)):
                        pts.append(p.mean(axis=0)/(v.W,v.H))
                if any(separate(a,b) for a,b in combinations(pts,2)):
                    self.conflicted.add(tag)
        return boxes,codes,rejected

class Monitor:
    """No durable item IDs, clearance, decision, notification or cross-session data."""
    def __init__(self):
        self.shelves=[m.Crossings("tag_shelf",q.c.AREAS[i:i+4]) for i in range(0,len(q.c.AREAS)-4,4)]
        self.last=-1
        self.ended=False
        self.records=[]

    def finish(self):
        self.ended=True
        for shelf in self.shelves:
            shelf.finish()

    def observe(self,t,views,conflicted):
        if self.ended or t!=self.last+1 or t>=q.COUNT or len(views)!=3:
            self.finish()
            raise ValueError("Invalid or broken recording")
        self.last=t
        conflict=set(conflicted)
        bycode={}
        for points in views:
            if len(points)>q.batch.MAX_UNITS or len({x[0] for x in points})!=len(points):
                self.finish()
                raise ValueError("Malformed observations")
            for k,x,y in points:
                bycode.setdefault(k,[]).append((x,y))
        agreed=[]
        for k,pts in bycode.items():
            if any(separate(a,b) for a,b in combinations(pts,2)):
                conflict.add(k)
            if len(pts)>=2 and k not in conflict:
                agreed.append((k,*pts[0]))
        onset=[]
        for shelf in self.shelves:
            for tag in conflict:
                unit=shelf.units.get(tag)
                if (unit and unit.stable is True and unit.candidate is False and 0<unit.hits<m.DWELL):
                    onset.append(t-unit.hits)
            shelf.matches(agreed,t)
        if onset:
            self.records.append(dict(reason="conflicting_positions",first=min(onset),last=t))

def detect(frames):
    decoder=m.Markers("tag_route",q.c.AREAS)
    spy=Detections(decoder.detector)
    decoder.detector=spy
    monitor=Monitor()
    try:
        for t,raw in enumerate(frames):
            views=[]
            conflicts=set()
            for name in q.e.NAMES:
                views.append(decoder.positions(q.e.transformed(raw,name)))
                conflicts.update(spy.conflicted)
            monitor.observe(t,views,conflicts)
        return monitor.records
    finally:
        monitor.finish()
        decoder.finish()

def evidence(home,frames,records):
    clips=[]
    for i,record in enumerate(records):
        a=max(0,record["first"]-4*v.FPS)
        b=min(len(frames),record["last"]+2*v.FPS+1)
        if not (a<=record["first"]<=record["last"]<b and b-a<=v.HISTORY):
            raise ValueError("Bad interval")
        path=home/("unassigned-%d.mp4"%i)
        v._encode(frames[a:b],path)
        read=list(v._frames(str(path),False,Event()))
        if len(read)!=b-a:
            raise ValueError("Incomplete video")
        # Verify every compressed sample against its expected source image.
        errs=[float(np.abs(q.e.pixels(x).astype(float)-q.e.pixels(y)).mean())
              for x,y in zip(frames[a:b],read,strict=True)]
        if max(errs)>5:
            raise ValueError("Changed evidence")
        clips.append(dict(record=record,start=a,count=b-a,worst_mae=round(max(errs),6)))
    return clips

def run():
    saved=json.loads((q.HERE/"comparison.json").read_text())
    if saved["model"]!=q.FROZEN or saved["code"]!=q.trial.digest(q.__file__):
        raise ValueError("Original changed")
    rows=[]
    for case in saved["controls"]:
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=q.create(root,case["band"],case["case"])
            frames=list(v._frames(str(path),False,Event()))
            if q.sha256(b"".join(frames)).hexdigest()!=case["sha256"]:
                raise ValueError("Wrong video")
            clips=evidence(root,frames,detect(frames))
            rows.append(dict(source=case["sha256"],clips=clips))
            print(case["case"],case["band"],len(clips),flush=True)
    return dict(generated=True,commercial=False,baseline=q.trial.digest(q.HERE/"comparison.json"),
                code=q.trial.digest(__file__),cases=rows)

if __name__=="__main__":
    q.cv.setNumThreads(1)
    path=q.HERE/"unassigned.json"
    verify=sys.argv[1:]==["--verify"]
    if not verify and (sys.argv[1:] or path.exists()):
        raise ValueError("Bad option")
    start=perf_counter()
    result=run()
    print("Seconds",perf_counter()-start)
    if verify:
        if result!=json.loads(path.read_text()):
            raise ValueError("Different context")
    else:
        with path.open("x") as f:
            json.dump(result,f,indent=1)
