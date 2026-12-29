"""Observe incomplete evidence in the local writer, never connect or notify."""
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
from . import batch,clips as c,replay as r
from edge import vision as v
from aisle18.replay import RUNS,write

HERE=RUNS/"interrupt31"
TYPES=("complete","eof","read_error","cancel","write_error","contact","idle")


def records(book):
    return [list(row) for row in book.db.execute(
            "SELECT decision,first,n,growing,(SELECT count(*) FROM notes WHERE clip=id) FROM footage ORDER BY id")]


def generate(mode,stop):
    end={"complete":60,"idle":7,"contact":12,"write_error":60}.get(mode,20)
    for tick,obs in enumerate(c.schedule("together")):
        if tick==end:
            if mode=="read_error":
                raise v.VisionError("Local interrupted input")
            if mode=="cancel":
                stop.set()
            break
        yield c.frame(obs,tick)


def run(mode,adapter=None):
    if mode not in TYPES:
        raise ValueError("Unknown generated case")
    stop=Event()
    detector=batch.Reader(c.AREAS)
    book=r.Notebook()
    total=0
    writes=[]
    error=False
    def source(path,flag,cancel):
        nonlocal total
        if path!="inert" or not flag or cancel is not stop:
            raise AssertionError("Only the generated source")
        for frame in generate(mode,stop):
            total+=1
            yield frame
    old=v._encode
    def encode(images,path):
        if stop.is_set():
            raise AssertionError("Write after cancellation")
        writes.append(len(images))
        if mode=="write_error" and len(images)>30:
            raise v.VisionError("Simulated full storage")
        return old(images,path)
    try:
        with TemporaryDirectory() as tmp,patch.object(v,"_frames",source),patch.object(v,"_encode",encode):
            try:
                if adapter is None:
                    v.run("inert",True,c.AREAS,50,Path(tmp),stop,lambda a:None,book.submit,lambda a:None,
                          cue_detector=detector)
                else:
                    adapter(book,Path(tmp),detector,stop)
            except v.VisionError as exc:
                if str(exc)!="Local interrupted input":
                    raise
                error=True
            entries=records(book)
            # Read the retained file, never infer what was saved from callbacks alone.
            for clip,start,n in book.db.execute("SELECT id,first,n FROM footage"):
                book.check_file(dict(clip=book.saved[clip][0],clip_start=start/v.FPS,duration=n/v.FPS))
            return dict(clips=entries,read=total,error=error,cancelled=stop.is_set(),writes=writes)
    finally:
        book.db.close()


if __name__=="__main__":
    if len(sys.argv)!=1 or (HERE/"before.json").exists():
        raise ValueError("No new inputs")
    output={}
    for name in TYPES:
        output[name]=run(name)
        print(name,output[name],flush=True)
    write(HERE/"before.json",output)
