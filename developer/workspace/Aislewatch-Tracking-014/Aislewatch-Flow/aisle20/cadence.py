"""C20. Explicit sampling ledger for generated constant-rate recordings only."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import time,math,sys
from aisle18 import flowlink,nano,repeat,compound
from aisle18.crossing import flow
from aisle18.replay import RUNS,frames,load,digest,write,memory
from aisle19 import full,joint,track
from aisle19.pairs import body
from . import fast,imports


HERE=RUNS/"cadence20"
RATES=(15,20,24,25,30,50,60)
SHOTS=[("shelf",fps) for fps in RATES]+[("quiet",25),("basket",25),("shelf",10),("missing",30)]


def clock(pairs):
    n=0
    for t,dt in pairs:
        if not math.isfinite(dt) or not math.isfinite(t) or not 1/61<=dt<=1/9:
            raise ValueError("INVALID_TIMEBASE")
        if not n:
            fps=round(1/dt)
            if fps not in RATES:
                raise ValueError("UNSUPPORTED_RATE")
        if abs(dt-1/fps)>1e-6 or abs(t-n/fps)>1e-6:
            raise ValueError("IRREGULAR_SAMPLES")
        n+=1
    if not n or n%fps or not 10<=n//fps<=60:
        raise ValueError("INCOMPLETE_SECONDS")
    return fps,n//fps


def grid(fps,duration,hz):
    if fps not in RATES or hz not in (10,15):
        raise ValueError("UNSUPPORTED_RATE")
    step=30//hz
    entries=[]
    previous=-1
    for slot in range(15 if hz==15 else 0,duration*30,step):
        # Round to the nearest physical image, earlier on ties.
        i=(2*slot*fps+29)//60
        if i<=previous or i>=fps*duration:
            raise ValueError("FRAME_REUSE")
        entries.append([slot,i,i/fps,i/fps-slot/30])
        previous=i
    return entries


def reader(source,stop,ledger,fps):
    pending=iter(ledger)
    row=next(pending,None)
    for i,(t,im,period) in enumerate(frames(source,stop,60,62)):
        if abs(t-i/fps)>1e-6 or abs(period-1/fps)>1e-6:
            raise ValueError("CLOCK_CHANGED")
        if row is None or i!=row[1]:
            continue
        # Only a virtual coordinate is supplied to legacy grid-based modules.
        # Physical PTS and source index remain on every output observation.
        # Preserve the native timebase bit-for-bit when there is no rate change.
        yield (t,im,period) if fps==30 else (row[0]/30,im,1/30)
        row=next(pending,None)
    if row is not None or stop.is_set():
        raise ValueError("MISSING_OBSERVATION")


def evaluate(video,params):
    start=time.perf_counter()
    sha=digest(video)
    timeline=[(t,delta) for t,im,delta in frames(video,Event(),60,62)]
    fps,end=clock(timeline)
    ledger={}
    for hz in (10,15):
        slots=grid(fps,end,hz)
        for r in slots:
            r[2]=timeline[r[1]][0]
            r[3]=r[2]-r[0]/30
        ledger[str(hz)]=slots
    def motion(src,stop,rate,max_seconds):
        if rate!=30 or src!=video:
            raise ValueError("Unexpected flow clock")
        return reader(src,stop,ledger["15"],fps)
    def locate(src,stop,rate,max_seconds):
        if rate!=10 or src!=video:
            raise ValueError("Unexpected tracking clock")
        return reader(src,stop,ledger["10"],fps)
    def shared(*args):
        main,pool,_,_=fast.strong(*args)
        return main,pool
    with ExitStack() as stack:
        stack.enter_context(patch.object(flow,"frames",motion))
        for module in (flowlink,nano,repeat,compound,body,joint,track):
            stack.enter_context(patch.object(module,"frames",locate))
        stack.enter_context(patch.object(full,"timing",shared))
        result=full.analyze(video,imports.ZONES,end,*params)
    if digest(video)!=sha or sha!=result["source_sha256"]:
        raise ValueError("CHANGED_INPUT")
    by_slot={name:{r[0]:r[1:3] for r in rows} for name,rows in ledger.items()}
    physical=[by_slot["15"][round(t*30)] for t in result["times"]]
    observed={r["item_id"]:[by_slot["10"][round(p[0]*30)] for p in r["points"]] for r in result["tracks"]}
    return dict(status="observations",source_sha256=sha,fps=fps,duration=end,
                source_times=physical,source_points=observed,stage_clock=ledger,
                grid_tracks=result["tracks"],elapsed_s=time.perf_counter()-start,peak_bytes=memory(),
                generated_only=True,staff=None,placement=None,commercial_release=False)


def stamp():
    return dict(code=digest(Path(__file__)),prior=imports.stamp(),plan=digest(HERE/"PLAN.md"),
                profiles=[list(v) for v in SHOTS])


def run(models,out):
    params=imports.init(models)
    out.mkdir(parents=True,exist_ok=False)
    before=stamp()
    write(out/"freeze.json",before)
    saved={}
    for tag,fps in SHOTS:
        name=tag+str(fps)
        with TemporaryDirectory() as temp:
            video=imports.fixture(Path(temp),tag,10,fps)
            try:
                result=evaluate(video,params)
            except ValueError as e:
                result=dict(status="unavailable",reason=str(e),source_sha256=digest(video),
                            generated_only=True,staff=None,placement=None,commercial_release=False)
            write(out/(name+".json"),result)
            print(name,result["status"],result.get("reason"),result.get("source_times"),flush=True)
            saved[name]=digest(out/(name+".json"))
    nano.config(models,2)
    if stamp()!=before:
        raise ValueError("Modified source")
    write(out/"predictions.json",saved)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
