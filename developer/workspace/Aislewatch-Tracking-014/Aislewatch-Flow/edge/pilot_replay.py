"""Local-only, opt-in replay adapter. Automatic observations have no POS authority."""
from collections import deque
import json
import math
from pathlib import Path
import re
import subprocess
import time

from . import markers, vision

MODES = ("pilot_shelves", "pilot_basket")
MAX_RECORDS = 2000
KINDS = {"pickup", "shelf", "basket", "cart", "review", "unresolved", "reopen"}


def private_upload(store, source):
    """A job owns exactly one private upload. Neither read nor unlink another path."""
    if not source:
        return False
    p=Path(source)
    if p.parent!=store.work or not re.fullmatch(r"upload-[a-f0-9]{32}",p.name):
        return False
    try:
        return (not p.is_symlink() and p.resolve(strict=True)==p and p.is_file()
                and 0 < p.stat().st_size <= 256 * 1024**2)
    except (OSError,RuntimeError):
        return False


def calibration(mode, zone, boundary=None):
    if mode not in MODES or not isinstance(zone, list) or len(zone) % 4:
        raise ValueError("Choose pilot shelf areas.")
    areas = [zone[i:i+4] for i in range(0, len(zone), 4)]
    basket = areas.pop() if areas and mode == "pilot_basket" else None
    if not 1 <= len(areas) <= markers.MAX_SHELVES:
        raise ValueError("Draw one to five shelves.")
    all_areas = areas + ([basket] if basket is not None else [])
    if boundary is not None:
        all_areas.append(boundary)
    for i, area in enumerate(all_areas):
        if (not isinstance(area, list) or len(area) != 4
                or any(type(a) not in (float, int) for a in area)
                or not markers.valid_zone(area)
                or any(not markers.valid_route(other + area) for other in all_areas[:i])):
            raise ValueError("Draw separate shelf, basket and coverage areas.")
    return {f"Shelf {i+1}": a for i, a in enumerate(areas)}, basket


def observation(event):
    """Allowlist only item evidence. Never retain raw crops or latent features."""
    kind = event["kind"]
    fields = ("item_id", "kind", "seconds", "source", "destination", "reason", "confidence", "verified", "box")
    row = {k:event[k] for k in fields}
    if kind not in KINDS or row["verified"] is not False:
        raise ValueError("Unsupported or automatically verified observation.")
    for key,n in (("item_id",96), ("source",128), ("reason",512), ("destination",128)):
        if key=="destination" and row[key] is None:
            continue
        if not isinstance(row[key], str) or not row[key].isprintable() or not 1<=len(row[key])<=n:
            raise ValueError("Invalid observation text.")
    for key,limit in (("seconds",vision.FILE_SECONDS), ("confidence",1)):
        if type(row[key]) not in (float,int) or not 0 <= row[key] <= limit:
            raise ValueError("Invalid observation time or confidence.")
    x,y,w,h=row["box"]
    if not (min(x,y)>=0 and min(w,h)>0 and x+w<=1.00001 and y+h<=1.00001):
        raise ValueError("Invalid observation area.")
    row["box"]=[float(v) for v in (x,y,w,h)]
    return row


def _frames_at(source, when, stop):
    """Seek previous six seconds and up to two more. Preserve source clock."""
    first = max(0,math.floor((when-6)*vision.FPS))
    command = vision._cmd(source,False)
    command[command.index("-i"):command.index("-i")] = ["-ss",str(first/vision.FPS)]
    command[-1:-1] = ["-frames:v",str(8*vision.FPS+1)]
    deadline = time.monotonic()+10
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=vision._env()) as child:
        try:
            while not stop.is_set() and time.monotonic() < deadline:
                try:
                    raw,_ = child.communicate(timeout=.15)
                    count,rem = divmod(len(raw),vision.NBYTES)
                    if child.returncode or rem or count <= 0 or first+count < when*vision.FPS-.5:
                        raise vision.VisionError("Review clip unavailable.")
                    return first, [raw[i:i+vision.NBYTES] for i in range(0,len(raw),vision.NBYTES)]
                except subprocess.TimeoutExpired:
                    continue
            raise vision.VisionError("Review export interrupted.")
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()


class Replay:
    """One decoder and item history per import, independent of clip chunks."""
    def __init__(self,store,cam,source,workdir,stop,publish):
        self.store,self.cid,self.source = store,cam["id"],source
        self.workdir,self.stop,self.publish = Path(workdir),stop,publish
        if cam["live"] or not private_upload(store,source):
            raise vision.VisionError("Pilot supports local recordings only.")
        with store.open() as db:
            run = db.execute("SELECT boundary FROM pilot_runs WHERE camera_id=?", (self.cid,)).fetchone()
        if not run:
            raise vision.VisionError("Missing replay settings.")
        self.boundary = json.loads(run[0])
        self.shelves,self.basket = calibration(cam["analysis"],json.loads(cam["zone"]),self.boundary)
        self.items = {}
        self.records = 0
        self.published = 0
        self.last = -1.

    def save(self, seq, event, result):
        with self.store.open(True) as db:
            db.execute("""INSERT INTO pilot_observations(camera_id,seq,item,kind,source_seconds,
                       original,result) VALUES(?,?,?,?,?,?,?)""",
                       (self.cid,seq,event["item_id"],event["kind"],event["seconds"],
                        json.dumps(event,allow_nan=False),result))

    def on_event(self, raw):
        if self.stop.is_set():
            return
        started = time.monotonic()
        event = observation(raw)
        item,kind,t=event["item_id"],event["kind"],event["seconds"]
        self.records += 1
        if self.records > MAX_RECORDS:
            raise vision.VisionError("Observation budget exceeded.")
        if t < self.last-1.e-5:
            # No joining identities across a clock reset in an uploaded file.
            self.items.clear()
            self.save(self.records,event,"clock_reset")
            raise vision.VisionError("Source clock moved backwards. Replay each continuous shot separately.")
        self.last=t
        state=self.items.get(item)
        if kind=="pickup" and not state:
            state={"start":t,"points":deque(maxlen=64),"open":True,"sent":False}
            self.items[item]=state
        if state:
            state["points"].append([t,*event["box"]])
            if kind in ("shelf","basket","cart","unresolved"):
                state["open"]=False
                state["placed"]=kind
            elif kind=="reopen" and state.get("placed") in ("basket","cart"):
                state.update(open=True,placed=None,sent=False)
        if kind!="review":
            self.save(self.records,event,"internal")
            return
        if not state or not state["open"] or self.boundary is None:
            self.save(self.records,event,"ineligible")
            return
        x,y,w,h=event["box"]
        bx,by,bw,bh=self.boundary
        if x+w<=bx or bx+bw<=x or y+h<=by or by+bh<=y:
            self.save(self.records,event,"outside_boundary")
            return
        if state["sent"]:
            self.save(self.records,event,"duplicate")
            return
        if self.published>=vision.FILE_EVENTS:
            self.save(self.records,event,"over_capacity")
            raise vision.VisionError("Replay review budget exceeded.")
        try:
            initial,frames = _frames_at(self.source,t,self.stop)
            pending = dict(kind="pilot_review",offset=t,features=None,
                pilot=(self.cid,self.records,event,started),
                reason=(f"Experimental replay. {event['source']} at {t:.2f} s. {event['reason']} "
                        f"Model score {event['confidence']:.2f}. Check the item and its destination."),
                track=dict(id=item,start=state["start"],end=t,source=event["source"],state="open",
                           destination=None,points=list(state["points"]),wrist_support=False,
                           verified=False,score=event["confidence"]))
            eid=vision._publish(frames,initial+len(frames)-1,pending,self.workdir,self.publish,self.stop)
        except (OSError,vision.VisionError):
            self.save(self.records,event,"clip_failed")
            raise
        if not eid:
            if self.stop.is_set():
                return
            raise vision.VisionError("Missing review receipt.")
        self.published+=1
        state["sent"]=True

    def run(self,analyze):
        # Shared decoder performs container checks for both CLI and worker.
        result=analyze(self.source,self.shelves,self.basket,stop=self.stop,on_event=self.on_event,
                       boundary=self.boundary,max_seconds=vision.FILE_SECONDS)
        if self.stop.is_set():
            return
        duration=result["duration_s"]
        if (not 0<duration<=vision.FILE_SECONDS or duration+.2<self.last
                or result.get("pose",False) is not False or result.get("notifications",False) is not False
                or result.get("verified",False) is not False
                or len(result["events"])!=self.records):
            raise vision.VisionError("Replay coverage could not be reconciled.")
        with self.store.open(True) as db:
            if db.execute("SELECT COUNT(*) FROM pilot_observations WHERE camera_id=?",
                          (self.cid,)).fetchone()[0]!=self.records:
                raise vision.VisionError("Observation ledger is incomplete.")
            db.execute("""UPDATE pilot_runs SET duration_s=?,callbacks=?,reviews=?,finished=1
                          WHERE camera_id=?""",(duration,self.records,self.published,self.cid))
