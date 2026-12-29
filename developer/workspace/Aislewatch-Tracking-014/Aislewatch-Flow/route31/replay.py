"""Generated imports and a recorded-frame stream substitute. No live transport or staff delivery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from time import perf_counter
from hashlib import sha256
import sqlite3
import json
import sys
from . import batch as b,clips as c,interrupt as j,before as old
from aisle18.replay import RUNS,digest,memory,load,write
from edge import vision as v,markers as m

HERE=old.HERE
OUTPUT=HERE/"observations.json"
FIELDS={"episode","action","zone","tick"}
ACTIONS={"shelf_exit","basket_seen","basket_exit","shelf_seen","gap"}


class Notebook:
    """One in-memory database per isolated source session. No connection to staff tables."""
    def __init__(self):
        self.db=sqlite3.connect(":memory:")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE footage(id INTEGER PRIMARY KEY, first INT NOT NULL, n INT NOT NULL,
                            decision INT NOT NULL UNIQUE, growing INT NOT NULL CHECK(growing IN (0,1)));
            CREATE TABLE notes(clip INT NOT NULL REFERENCES footage(id) ON DELETE CASCADE,
                            seq INT NOT NULL, episode INT NOT NULL, action TEXT NOT NULL,
                            zone INT NOT NULL, tick INT NOT NULL,
                            PRIMARY KEY(clip,seq),UNIQUE(episode,action,tick));
        """)
        self.saved={}

    @staticmethod
    def check_file(event):
        path=Path(event["clip"])
        first=round(event["clip_start"]*v.FPS)
        total=round(event["duration"]*v.FPS)
        if first<0 or total<=0 or total>v.HISTORY or not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing video evidence")
        # Decode the actual written MP4 and check every frame under a bounded budget.
        codec=c.cv.VideoCapture(str(path),c.cv.CAP_FFMPEG)
        try:
            for i in range(total):
                ok,im=codec.read()
                if not ok or im.shape!=(v.H,v.W,3):
                    raise ValueError("Incomplete evidence")
            if codec.read()[0]:
                raise ValueError("Extra frames")
        finally:
            codec.release()
        return first,total,path

    def submit(self,event):
        if (event["kind"]!="tag_review" or event["features"] is not None or "tag_id" in event or
                not 1<=len(event["observations"])<=3*b.MAX_UNITS):
            raise ValueError("Unsupported evidence")
        poster=Path(event["poster"])
        if not poster.is_file() or not poster.stat().st_size:
            raise ValueError("Preview missing")
        first,n,path=self.check_file(event)
        decision=event["decision_tick"]
        if not first<=decision<first+n:
            raise ValueError("Missing decision")
        with self.db:
            clip=self.db.execute("INSERT INTO footage(first,n,decision,growing) VALUES(?,?,?,?)",
                       (first,n,decision,int(event.get("extending",False)))).lastrowid
            for seq,r in enumerate(event["observations"]):
                if (set(r)!=FIELDS or r["action"] not in ACTIONS or
                    not all(type(r[k]) is int for k in ("tick","zone","episode")) or
                    not first<=r["tick"]<=decision or not 0<=decision-r["tick"]<=v.MAX_PEAK_LAG or
                    r["episode"]<1 or not 0<=r["zone"]<=6 or (r["action"]=="gap")!=(r["zone"]==0)):
                    raise ValueError("Unbound marker observation")
                self.db.execute("INSERT INTO notes VALUES(?,?,?,?,?,?)",
                      (clip,seq,r["episode"],r["action"],r["zone"],r["tick"]))
        self.saved[clip]=(path,poster)
        if not event.get("extending"):
            return None
        def complete(new):
            start,total,patchfile=self.check_file(new)
            if start>first or start+total<first+n:
                raise ValueError("Short replacement")
            with self.db:
                updated=self.db.execute("UPDATE footage SET first=?,n=?,growing=0 WHERE id=? AND growing=1",
                                        (start,total,clip))
                if updated.rowcount!=1:
                    raise ValueError("Stale update")
                patchfile.replace(path)
        return complete

    def report(self):
        if self.db.execute("SELECT count(*) FROM footage WHERE growing=1").fetchone()[0]:
            raise ValueError("Incomplete extension")
        files=self.db.execute("SELECT id,first,n FROM footage ORDER BY id").fetchall()
        groups=[]
        notes=[]
        for key,start,n in files:
            if not all(p.exists() for p in self.saved[key]):
                raise ValueError("Lost media")
            rows=self.db.execute("SELECT episode,action,zone,tick FROM notes WHERE clip=? ORDER BY seq",(key,)).fetchall()
            if not rows or any(not start<=r[3]<start+n for r in rows):
                raise ValueError("Missing observation")
            notes.extend([list(row) for row in rows])
            groups.append([start,n,len(rows)])
        return dict(notes=notes,clips=groups,decisions=0,alerts=0,verified=False)


def process(path,home,stream,alternative=True):
    reader=b.Reader(c.AREAS)
    if not alternative:
        raise ValueError("Baseline is measured separately")
    stop=Event()
    status=[]
    original=v._frames
    signature=sha256()
    count=0
    def controlled(source,live,cancel):
        nonlocal count
        if live!=stream or source!="private-generator" or cancel is not stop:
            raise AssertionError("Unexpected transport")
        # Both modes decode the identical local file through the real parser.
        # Never use the logical live flag to open a stream.
        for raw in original(str(path),False,stop):
            count+=1
            signature.update(raw)
            yield raw
    book=Notebook()
    try:
        with patch.object(v,"_frames",controlled):
            v.run("private-generator",stream,c.AREAS,50,home,stop,lambda frame:None,
                  book.submit,status.append,cue_detector=reader)
        if status!=["online" if stream else "processing"] or stop.is_set() or not reader.events.ended:
            raise ValueError("Incomplete stream branch")
        return dict(book.report(),frames=count,signature=signature.hexdigest())
    finally:
        book.db.close()


def study():
    c.cv.setNumThreads(1)
    versions={k:digest(Path(x.__file__)) for k,x in (("batch",b),("clips",c),("interrupt",j),
              ("before",old),("vision",v),("markers",m))}
    versions.update(replay=digest(Path(__file__)),baseline=digest(HERE/"before.json"),
                    resumed=digest(HERE/"interrupted.json"),plan=digest(HERE/"PLAN.md"))
    records={}
    start=perf_counter()
    legacy=load(HERE/"before.json")
    if legacy["code"]!={p.name:digest(p) for p in map(Path,[old.__file__,c.__file__,m.__file__,v.__file__,old.flow.__file__])}:
        raise ValueError("Changed original")
    extended=load(HERE/"interrupted.json")
    for group,items in (("original",c.KINDS),("resumed",j.CASES)):
        for name in items:
            with TemporaryDirectory() as tmp:
                home=Path(tmp)
                path=(c.create if group=="original" else j.create)(home,name)
                before=old.baseline(home,name,c.decode(path))
                if before!=(legacy["records"] if group=="original" else extended)[name] or before["decode_errors"]:
                    raise ValueError("Changed or failed control "+name)
                views=[process(path,home/str(i),bool(i)) for i in (0,1)]
                if (views[0]!=views[1] or before["samples"]!=views[0]["frames"]):
                    raise ValueError("Path mismatch "+name)
                records[group+"/"+name]=dict(baseline=before,result=views[0])
                print(group,name,len(views[0]["notes"]),len(views[0]["clips"]),flush=True)
    return dict(versions=versions,records=records,elapsed_s=perf_counter()-start,peak_bytes=memory(),
               generated=True,qualification=False,hardware=False,cv=c.cv.__version__)


if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:
        saved=load(OUTPUT)
        actual=study()
        for key in ("elapsed_s","peak_bytes"):
            actual[key]=saved[key]
        if actual!=saved:
            raise ValueError("Result changed")
    elif not sys.argv[1:] and not OUTPUT.exists():
        result=study()
        write(OUTPUT,result)
        print(result["elapsed_s"],result["peak_bytes"])
    else:
        raise ValueError("Existing output or invalid option")
