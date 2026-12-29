"""Exercise generated YUV only. No input paths, camera, application or real notebook."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import hashlib
import json
import sqlite3

import numpy as np
from edge import vision as v
from route31 import batch,clips as c,context,replay

MODES=("eof","read","cancel","mixed_short","mixed_full","ordinary","commit","encode")
ERROR="Generated end-of-input failure"


def samples(mode,stop):
    if mode not in MODES:
        raise ValueError("Unknown generated schedule")
    if mode in ("eof","read","cancel"):
        for t in range(220):
            yield c.frame([(7,c.A),(27,c.C)],t)
        for t,units in enumerate(c.schedule("long")):
            if t==12:
                break
            yield c.frame(units,220+t)
        if mode=="read":
            raise v.VisionError(ERROR)
        if mode=="cancel":
            stop.set()
        return
    limit={"mixed_short":39,"mixed_full":46}.get(mode,60)
    for t,units in enumerate(c.schedule("together")):
        if t==limit:
            break
        if mode.startswith("mixed") and t>=16:
            units=units[:1]
        yield c.frame(units,t)


class Book(replay.Notebook):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.denied=0

    @contextmanager
    def during_extension(self):
        if self.mode!="commit" or self.denied:
            yield
            return
        def authorize(op,verb,*unused):
            if op==sqlite3.SQLITE_TRANSACTION and verb=="COMMIT" and self.denied==0:
                self.denied+=1
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        self.db.set_authorizer(authorize)
        try:
            yield
        finally:
            self.db.set_authorizer(None)

    def submit(self,event):
        callback=super().submit(event)
        if callback:
            def extend(update):
                with self.during_extension():
                    callback(update)
            return extend


def decoded(path):
    # Recover an independent frame number from the generated moving top stripe.
    cap=c.cv.VideoCapture(str(path),c.cv.CAP_FFMPEG)
    ticks=[]
    try:
        while len(ticks)<=v.HISTORY:
            ok,im=cap.read()
            if not ok:
                return ticks
            if im.shape!=(v.H,v.W,3):
                raise ValueError("Shape changed")
            gray=im[1:6,:,0].mean(axis=0)
            trace=np.convolve(gray,[1/3]*3,mode="valid")[5:605:2]
            if trace.min()>120:
                raise ValueError("Unobservable clock stripe")
            ticks.append(int(trace.argmin()))
        raise ValueError("Oversized file")
    finally:
        cap.release()


def readout(book,status):
    clips=[]
    for i,key in enumerate(book.db.execute("SELECT id,first,n,decision,growing FROM footage ORDER BY id")):
        cid,start,n,decision,growing=key
        notes=[list(row) for row in book.db.execute(
            "SELECT episode,action,zone,tick FROM notes WHERE clip=? ORDER BY seq",(cid,))]
        ticks=[r[-1] for r in notes]
        lo=max(0,min(ticks)-v.EVIDENCE_BEFORE)
        hi=max(ticks)+v.EVIDENCE_AFTER
        actual=decoded(book.saved[cid][0])
        clips.append(dict(decision=decision,notes=notes,expected=[lo,hi],declared=[start,start+n],
                          decoded=[actual[0],actual[-1]+1] if actual else None,
                          aligned=actual==list(range(start,start+n)),growing=growing,status=status[i]))
    return clips


def run(mode,adapter):
    stop=Event()
    book=Book(mode)
    writes=[]
    count=0
    source_hash=hashlib.sha256()
    def source(name,live,cancel):
        nonlocal count
        if name!="inert" or live is not True or cancel is not stop:
            raise ValueError("Unexpected source")
        for frame in samples(mode,stop):
            count+=1
            source_hash.update(frame)
            yield frame
    book.generated_source=source
    original=v._encode
    def encode(frames,path):
        if stop.is_set():
            raise AssertionError("Write after cancellation")
        writes.append(len(frames))
        if len(frames)>v.SHORT_WINDOW and mode=="encode":
            raise v.VisionError("Generated writer failure")
        return original(frames,path)
    error=False
    try:
        with TemporaryDirectory() as tmp,patch.object(v,"_frames",source),patch.object(v,"_encode",encode):
            home=Path(tmp)
            try:
                adapter(book,home,batch.Reader(c.AREAS),stop)
            except v.VisionError as exc:
                if str(exc)!=ERROR:
                    raise
                error=True
            return dict(source=source_hash.hexdigest(),n=count,error=error,cancel=stop.is_set(),
                        writes=writes,denied=book.denied,peak=adapter.high,
                        clips=readout(book,adapter.status),files=len(list(home.glob("*.mp4"))))
    finally:
        book.db.close()


def series(cls):
    c.cv.setNumThreads(1)
    return {m:run(m,cls()) for m in MODES}


if __name__=="__main__":
    print(json.dumps(series(context.Context),indent=2))
