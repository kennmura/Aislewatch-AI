"""Local generated recorder replay. Do not start or patch an application."""
from collections import deque
from pathlib import Path
from types import FunctionType
from threading import Event
import sys
import sqlite3
from aisle18.replay import digest,load,write
from . import short as demo,clips as c
from edge import vision as v

HERE=demo.HERE


class Context:
    """A single source, one invocation, no cross-session continuation."""
    def __init__(self):
        self.busy=False
        self.status=[]
        self.high=0

    def __call__(self,book,home,detector,stop):
        if self.busy or book.saved:
            raise ValueError("Use a fresh session")
        self.busy=True
        db=book.db
        db.execute("""CREATE TABLE context31(
                   clip INTEGER PRIMARY KEY REFERENCES footage(id) ON DELETE CASCADE,
                   expected_first INTEGER NOT NULL,expected_end INTEGER NOT NULL,
                   result TEXT NOT NULL DEFAULT 'waiting')""")
        retained=deque(maxlen=v.HISTORY)
        count=0
        finished=False
        interrupted=False
        pending={}
        def frames(name,live,cancel):
            nonlocal count,finished,interrupted
            if name!="inert" or live is not True or cancel is not stop:
                raise ValueError("Local rehearsal only")
            try:
                for raw in v._frames(name,live,cancel):
                    if stop.is_set():
                        break
                    if type(raw) is not bytes or len(raw)!=v.NBYTES:
                        raise v.VisionError("Incomplete image")
                    retained.append(raw)
                    self.high=max(self.high,len(retained))
                    count+=1
                    yield raw
                finished=True
            except v.VisionError:
                interrupted=True
                raise
        def save(event):
            callback=book.submit(event)
            peak=round(event["offset"]*v.FPS)
            key=db.execute("SELECT id FROM footage WHERE decision=?",(event["decision_tick"],)).fetchone()[0]
            with db:
                db.execute("INSERT INTO context31(clip,expected_first,expected_end) VALUES(?,?,?)",
                           (key,max(0,peak-v.EVIDENCE_BEFORE),peak+v.EVIDENCE_AFTER))
            if callback:
                pending[key]=callback
                def extend(update):
                    if not stop.is_set():
                        callback(update)
                        del pending[key]
                return extend
        # Bind an isolated function namespace. Never replace methods of the original worker.
        run=FunctionType(v.run.__code__,vars(v)|{"_frames":frames},v.run.__name__,v.run.__defaults__,v.run.__closure__)
        try:
            run("inert",True,c.AREAS,50,home,stop,lambda frame:None,save,lambda s:None,cue_detector=detector)
        finally:
            rows=db.execute("""SELECT id,first,n,growing,expected_first,expected_end
                          FROM footage JOIN context31 ON clip=id ORDER BY id""").fetchall()
            for key,start,n,growing,lo,hi in rows:
                # Never respond to cancellation by producing additional media.
                # Only a short *input* merits salvage. A failed writer keeps its
                # last valid result without retrying at elevated storage load.
                if (not stop.is_set() and (finished or interrupted) and growing and key in pending
                        and count-len(retained)<=lo<=start and start+n<count<hi):
                    callback=pending[key]
                    segment=list(retained)[lo-(count-len(retained)):]
                    if len(segment)==count-lo and not stop.is_set():
                        v._extend(segment,lo,home,callback,stop)
                first,length=db.execute("SELECT first,n FROM footage WHERE id=?",(key,)).fetchone()
                if first==lo and first+length==hi:
                    result="window_complete"
                elif stop.is_set():
                    result="short_cancelled"
                elif first+length<min(count,hi) or first>lo:
                    result="short_write"
                elif interrupted:
                    result="short_read"
                elif finished and count<hi:
                    result="short_eof"
                else:
                    result="short_unknown"
                with db:
                    db.execute("UPDATE footage SET growing=0 WHERE id=?",(key,))
                    db.execute("UPDATE context31 SET result=? WHERE clip=?",(result,key))
                self.status.append(result)
            pending.clear()
            retained.clear()


def one(mode):
    guard=Context()
    data=demo.run(mode,guard)
    data.update(status=guard.status,held=guard.high)
    return data


def assess(old,results):
    if set(old)!=set(results) or set(results)!=set(demo.TYPES):
        raise ValueError("Incomplete scenario set")
    states={"complete":"window_complete","eof":"short_eof","read_error":"short_read",
            "write_error":"short_write","cancel":"short_cancelled","contact":"short_eof"}
    for mode,row in results.items():
        original=old[mode]
        if (any(original[k]!=row[k] for k in ("read","cancelled","error")) or
            len(row["clips"])!=len(original["clips"]) or row["held"]!=min(row["read"],v.HISTORY) or
            row["status"]!=[states.get(mode)]*len(row["clips"])):
            raise ValueError("Changed recording or status "+mode)
        for a,b in zip(original["clips"],row["clips"],strict=True):
            if (b[3]!=0 or a[0]!=b[0] or a[-1]!=b[-1] or not 0<=b[1]<=a[1] or
                not a[1]+a[2]<=b[1]+b[2]<=row["read"]):
                raise ValueError("Changed or missing event")
            if mode in {"eof","read_error"} and b[1]+b[2]!=row["read"]:
                raise ValueError("Truncated recovered context")
        if mode not in {"eof","read_error"} and row["writes"]!=original["writes"]:
            raise ValueError("Unexpected extra media")


def check():
    old=load(HERE/"before.json")
    data={name:one(name) for name in demo.TYPES}
    assess(old,data)
    return dict(versions=dict(guard=digest(Path(__file__)),prior=digest(Path(demo.__file__)),
          plan=digest(HERE/"PLAN.md"),observations=digest(HERE/"before.json")),
          generated=True,scope="in-memory",hardware=False,release=False,results=data)


if __name__=="__main__":
    out=HERE/"after.json"
    if sys.argv[1:]==["--verify"]:
        if check()!=load(out):
            raise ValueError("Recovery changed")
    elif not sys.argv[1:] and not out.exists():
        write(out,check())
    else:
        raise ValueError("No new inputs")
    for name,row in load(out)["results"].items():
        print(name,row["clips"],row["status"])
