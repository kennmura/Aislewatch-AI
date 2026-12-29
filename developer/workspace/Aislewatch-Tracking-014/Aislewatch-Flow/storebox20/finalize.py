"""Private bounded short-clip fallback in an isolated generated replay."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event,RLock
from unittest.mock import patch
import json,os,socket,sys,time
from .formats import vision,doctor,make,checksum,HERE,PROFILES,CASES


class Session:
    def __init__(self,root,stop):
        self.root=root
        self.stop=stop
        self.frames=deque(maxlen=vision.HISTORY)
        self.n=0
        self.entries={}
        self.active=True
        self.lock=RLock()
        self.next_id=0
        self.finished=False
        self.hooks=[]

    def observe(self,raw):
        if not self.active or self.stop.is_set() or self.finished or len(raw)!=vision.NBYTES:
            raise ValueError("Unusable input")
        self.frames.append(raw)
        self.n+=1
        return raw

    def receive(self,event):
        with self.lock:
            if not self.active or self.stop.is_set():
                return
            self.next_id+=1
            key=self.next_id
            size=doctor.decoded_count(vision,vision.ffmpeg(),event["clip"])
            peak=round(event["offset"]*vision.FPS)
            first=round(event["clip_start"]*vision.FPS)
            if not first<=peak<first+size<=self.n or size!=round(event["duration"]*vision.FPS):
                raise ValueError("Invalid review")
            state="extending" if event.get("extending") else "short"
            self.entries[key]=dict(clip=event["clip"],poster=event["poster"],state=state,peak=peak,
                     first=first,initial=first+size,last=first+size)
        def callback(new):
            return self.replace(key,new,complete=True)
        self.hooks.append(callback)
        return callback

    def replace(self,key,new,complete,fail=False):
        with self.lock:
            if not self.active or self.stop.is_set() or key not in self.entries:
                return False
            row=self.entries[key]
            if row["state"]!="extending":
                return False
            path=Path(new["clip"])
            if (path.resolve().parent!=self.root.resolve() or path.is_symlink() or
                    row["clip"].is_symlink() or not row["clip"].is_file()):
                return False
            first=round(new["clip_start"]*vision.FPS)
            count=doctor.decoded_count(vision,vision.ffmpeg(),path)
            last=first+count
            target=row["peak"]+vision.EVIDENCE_AFTER
            if (first>row["first"] or first<0 or last<=row["last"] or last>min(target,self.n)
                or count!=round(new["duration"]*vision.FPS) or bool(complete)!=(last==target)):
                return False
            if fail:
                raise PermissionError("Generated contention")
            path.replace(row["clip"])
            row.update(first=first,last=last,state="saved" if complete else "short")
            return True

    def forget(self):
        with self.lock:
            for row in self.entries.values():
                for k in ("clip","poster"):
                    row[k].unlink(missing_ok=True)
            self.entries.clear()

    def close(self,clean,fail=False):
        with self.lock:
            if not self.active:
                return
            try:
                for key,row in self.entries.items():
                    if row["state"]!="extending":
                        continue
                    try:
                        if not clean or self.stop.is_set() or not self.finished:
                            continue
                        start=max(0,row["peak"]-vision.EVIDENCE_BEFORE)
                        end=min(self.n,row["peak"]+vision.EVIDENCE_AFTER)
                        base=self.n-len(self.frames)
                        if start<base or end<=row["last"] or end>=row["peak"]+vision.EVIDENCE_AFTER:
                            continue
                        tmp=self.root/("tail-"+str(key)+".mp4")
                        try:
                            vision._encode(list(self.frames)[start-base:end-base],tmp)
                            self.replace(key,dict(clip=tmp,clip_start=start/vision.FPS,
                                          duration=(end-start)/vision.FPS),False,fail)
                        finally:
                            tmp.unlink(missing_ok=True)
                    except (PermissionError,OSError,vision.VisionError,doctor.DiagnosticError):
                        pass
                    finally:
                        if row["state"]=="extending":
                            row["state"]="short"
            finally:
                self.active=False
                self.frames.clear()


def replay(profile,duration,peak,mode):
    if profile not in PROFILES or (duration,peak) not in CASES or mode not in (
            "normal","error","cancel","replace_failure","deleted","rollover"):
        raise ValueError("Expected local control")
    with TemporaryDirectory() as temp,patch.dict(os.environ,AISLEWATCH_POSE_MODEL="",AISLEWATCH_PHONE_ENABLED="0"), \
          patch.object(socket,"socket",side_effect=AssertionError("Network disabled")):
        root=Path(temp)
        sample=make(root,profile,duration,peak)
        stop=Event()
        session=Session(root,stop)
        decode=vision._frames
        status=[]
        def generated(source,live,cancel):
            if source!=str(sample) or not live or cancel is not stop:
                raise ValueError("Unapproved source")
            for raw in decode(str(sample),False,stop):
                if session.n==47 and mode in ("error","cancel"):
                    if mode=="error":
                        raise ConnectionError("Generated disconnect")
                    stop.set()
                    return
                yield session.observe(raw)
            session.finished=True
        clean=False
        try:
            with patch.object(vision,"_frames",generated):
                vision.run(str(sample),True,[0,0,1,1],50,root,stop,lambda _:None,session.receive,status.append)
            clean=not stop.is_set()
            if mode=="deleted":
                session.forget()
            if mode=="rollover":
                session.close(False)
        except ConnectionError:
            if mode!="error":
                raise
        finally:
            session.close(clean,mode=="replace_failure")
        if status!=["online"] or session.frames or session.active:
            raise ValueError("Stale session")
        updated=[fn({}) for fn in session.hooks]
        events=[]
        for i,row in session.entries.items():
            n=doctor.decoded_count(vision,vision.ffmpeg(),row["clip"])
            if n!=row["last"]-row["first"]:
                raise ValueError("Length mismatch")
            events.append(dict(peak=row["peak"]/vision.FPS,first_end=row["initial"]/vision.FPS,
                    start=row["first"]/vision.FPS,stop=row["last"]/vision.FPS,frames=n,
                    poster=checksum(row["poster"]),state=row["state"],late_update=updated[i-1]))
        if len(list(root.iterdir()))!=1+2*len(events):
            raise ValueError("Unaccounted temporary file")
        return dict(profile=profile,duration=duration,peak=peak,mode=mode,events=events,received=session.n)


def run(out):
    start=time.perf_counter()
    data=[]
    for profile in PROFILES:
        for duration,peak in CASES:
            row=replay(profile,duration,peak,"normal")
            data.append(row)
            print(profile,duration,peak,[(e["state"],e["stop"]) for e in row["events"]],flush=True)
    for fault in ("error","cancel","replace_failure","deleted","rollover"):
        data.append(replay("avc",10,8,fault))
    with out.open("x",encoding="utf8") as f:
        json.dump(dict(generated=True,release=False,code=checksum(Path(__file__)),plan=checksum(HERE/"EOF-PLAN.md"),
             rows=data,elapsed_s=time.perf_counter()-start),f,indent=2)


if __name__=="__main__":
    run(Path(sys.argv[1]))
