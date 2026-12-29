"""Reproduce the original route timing and storage on generated inputs only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from edge import flow,markers as m,vision as v
from edge.db import Storage,stamp,uid
from . import clips as c
from aisle18.replay import write,RUNS,digest

HERE=RUNS/"route31"


def route(frames):
    d=m.Markers("tag_route",c.AREAS)
    seen=[]
    events=[]
    for tick,image in enumerate(frames):
        positions=d.positions(image)
        seen.append(sorted(tag for tag,_,_ in positions))
        e=d.tracker.step(positions,tick)
        if e:
            events.append(e)
    final=d.finish()
    if final:
        events.append(final)
    return seen,events


def stored(home,events):
    store=Storage(home)
    store.initialize()
    with store.open(True) as db:
        flow.migrate(db)
        inputs=[]
        for e in events:
            key=uid()
            now=stamp()
            db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,
                    duration,offset,tag_id) VALUES (?,?,?,?,?,?,8,?,?)""",
                    (key,"fixture","source",e["kind"],e["reason"],now,e["offset"],e["tag_id"]))
            flow.record(db,key,e,False,now)
            inputs.append(key)
        out=[]
        for key,e in zip(inputs,events,strict=True):
            info=flow.details(db,key)
            out.append([e["tag_id"],e["kind"],round(e["offset"]*v.FPS),
                    inputs.index(info["unit_root"]),info["disposition"]])
        return out


def baseline(home,name,frames):
    seen,events=route(frames)
    expected=[sorted(i for i,p in obs) for obs in c.schedule(name)]
    if name=="duplicate":
        expected[12]=[]
    missed=sum(a!=b for a,b in zip(expected,seen,strict=True))
    return dict(samples=len(frames),decode_errors=missed,rows=stored(home/"db",events))


def run():
    c.cv.setNumThreads(1)
    out=HERE/"before.json"
    if out.exists():
        raise ValueError("Previous experiment exists")
    records={}
    for name in c.KINDS:
        with TemporaryDirectory() as tmp:
            home=Path(tmp)
            path=c.create(home,name)
            records[name]=baseline(home,name,c.decode(path))
            print(name,records[name],flush=True)
    write(out,dict(generated=True,release=False,records=records,
          code={p.name:digest(p) for p in map(Path,[__file__,c.__file__,m.__file__,v.__file__,flow.__file__])}))


if __name__=="__main__":
    import sys
    if len(sys.argv)!=1:
        raise ValueError("Fixed fixtures only")
    run()
