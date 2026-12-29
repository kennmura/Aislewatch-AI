"""Deterministic fault injection. Virtual time and generated FFmpeg media only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import json
from edge import vision
from storebox17 import doctor
from .control import baseline,fixture
from .timeline import Timeline,Tick,SessionLost
from .overload import trial

FAULTS = {"gap":"sequence", "reset":"presentation", "drift":"drift",
          "queue":"backlog", "silence":"silence", "encoder":"completion_lag"}


def require(ok):
    if not ok:
        raise AssertionError("Unexpected local fault outcome")


def episode(root,frames,gate,start,mode):
    """Fresh detector per connection. Simulated timestamps never come from a camera."""
    clock = start
    reader = gate.begin(clock)
    current = None
    first = None
    emitted = []
    count = 0
    disposition = "clean"
    encode = vision._encode
    def stream(*_):
        nonlocal current,clock,first,count
        for n,frame in enumerate(frames):
            capture = start+n*200
            clock = capture
            pts = n*(220 if mode=="drift" else 200)
            seq = n
            count += 1
            if n==12:
                if mode=="gap":
                    seq+=1
                elif mode=="reset":
                    pts=0
                elif mode=="queue":
                    clock+=1400
                elif mode=="silence":
                    clock+=6000
                    require(gate.preview(clock) is None and gate.stats()["state"]=="offline")
                    try:
                        gate.ingest(reader,Tick(seq,pts,capture),clock)
                    except SessionLost as failure:
                        require(str(failure)=="revoked")
                    else:
                        raise AssertionError("Reader survived a silent interval")
                    raise SessionLost("silence")
            current = gate.ingest(reader,Tick(seq,pts,capture),clock)
            if current is not None:
                if first is None:
                    first = current.capture_ms
                yield frame
    def encode_with_delay(*args):
        nonlocal clock
        encode(*args)
        if mode=="encoder":
            clock+=6000
    def preview(data):
        gate.cache(current,clock,data)
    def commit(event):
        # Synchronous, local test sink. No storage, notifications, server or route.
        gate.apply(current,clock,lambda:emitted.append(dict(event,
            virtual_peak_ms=first-start+round(event["offset"]*1000))))
    with TemporaryDirectory(dir=root) as tmp, patch.object(vision,"_frames",stream), \
            patch.object(vision,"_encode",encode_with_delay):
        try:
            vision.run("synthetic",True,[0,0,1,1],50,Path(tmp),Event(),preview,commit,lambda _:None)
        except SessionLost as exc:
            disposition=str(exc)
            require(gate.preview(clock) is None and not emitted)
            require(not any(Path(tmp).iterdir()))
        finally:
            gate.end(reader)
        require(gate.preview(clock) is None)
        stats = dict(condition=mode, result=disposition, scheduled_samples=len(frames),
                     offered_samples=count, unoffered_samples=len(frames)-count,
                     local_events=len(emitted),simulated_elapsed_ms=clock-start)
        if mode=="clean":
            require(len(emitted)==1 and count==len(frames))
            event=emitted[0]
            decoded=doctor.decoded_count(vision,vision.ffmpeg(),event["clip"])
            require(event["kind"]=="shelf_change" and decoded==round(event["duration"]*vision.FPS))
            require(event["virtual_peak_ms"]==3000)
            stats.update(clip_frames=decoded,virtual_peak_ms=event["virtual_peak_ms"])
        else:
            require(disposition==FAULTS[mode])
    return stats


def capacity():
    """Two independent virtual queues. No wall-clock performance inference."""
    gates=[Timeline(),Timeline()]
    sessions=[c.begin(0) for c in gates]
    delay=[10,10]
    retry=[0,0]
    summaries=[dict(scheduled=300,commits=0,warming=0,faults=0,waiting=0,
                    max_wait_samples=0,first_recovery=None) for _ in gates]
    for n in range(300):
        now=n*200
        for i,(g,d) in enumerate(zip(gates,summaries)):
            if n<retry[i]:
                d["waiting"]+=1
                require(g.preview(now) is None)
                continue
            if n==retry[i] and n>0:
                sessions[i]=g.begin(now)
            lag=1400 if (i==0 and 60<=n<175) else 0
            try:
                r=g.ingest(sessions[i],Tick(n,now-lag,now-lag),now)
                if not r:
                    d["warming"]+=1
                    continue
                g.apply(r,now,lambda:d.update(commits=d["commits"]+1))
                delay[i]=10
                if d["faults"] and d["first_recovery"] is None:
                    d["first_recovery"]=n
                require(not lag)
            except SessionLost:
                d["faults"]+=1
                retry[i]=n+delay[i]
                d["max_wait_samples"]=max(d["max_wait_samples"],delay[i])
                delay[i]=min(300,delay[i]*2)
                require(g.preview(now) is None)
    for gate,session,d in zip(gates,sessions,summaries):
        gate.end(session)
        require(d["scheduled"]==sum(d[k] for k in ("commits","warming","faults","waiting")))
        d["guard"]=gate.stats()
    require(summaries[0]["first_recovery"] is not None and summaries[0]["first_recovery"]>=175)
    require(summaries[1]["commits"]==298 and not summaries[1]["faults"])
    return summaries


def run():
    with fixture() as (root,raw):
        control=baseline(root,raw)
        gate=Timeline()
        base=0
        trials=[]
        for mode in FAULTS:
            for action in (mode,"clean"):
                r=episode(root,raw,gate,base,action)
                trials.append(r)
                # Every virtual episode owns its complete scheduled time slot.
                base+=max(10000,r["simulated_elapsed_ms"]+200)
        require(control["stale_events_accepted"]==1)
        require(gate.stats()["counts"]["committed"]==len(FAULTS))
        require(len(list(root.iterdir()))==1)
        queues=capacity()
        drain=trial()
        require(drain[0]["first_recovery"]<queues[0]["first_recovery"])
        require(drain[0]["ready"]>queues[0]["commits"])
        require(drain[1]["ready"]==queues[1]["commits"])
        return dict(status="NO-GO",generated=True, hardware=False, real_coverage=None,
                availability=None, real_delivery_latency=None,clock="virtual",fps=vision.FPS,
                fixture=control,sessions=trials,guard=gate.stats(),queues=queues,drain=drain,
                notifications=False,release=False)


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
