"""Camera supervision for one edge process. The phone provider receives no images."""
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time

from . import vision, behavior, markers, journey, flow, shelf_ml, interaction_ml, placement
from . import pilot_replay
from .alerts import AlertHub
from .phone import Phone
from .db import stamp, uid
from .entitlements import entitlement

log = logging.getLogger("aislewatch.workers")


@dataclass
class Job:
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class Supervisor:
    def __init__(self, storage):
        self.store = storage
        self.alerts = AlertHub()
        self.phone = Phone(storage)
        self.lock = threading.RLock()
        self.halt = threading.Event()
        self.jobs = {}
        self.previews = {}
        self.maintenance = threading.Thread(target=self._maintain, daemon=True)

    def startup(self):
        # Recover only entries owned by this application after unclean shutdown.
        for p in self.store.work.iterdir():
            if p.is_dir() and p.name.startswith("camera-") and not p.is_symlink():
                shutil.rmtree(p)
            elif re.fullmatch(r"upload-[a-f0-9]{32}", p.name):
                p.unlink()
        with self.store.open(True) as db:
            db.execute("UPDATE cameras SET enabled=0,status='canceled',updated_at=? WHERE live=0 AND enabled=1", (stamp(),))
            db.execute("UPDATE cameras SET status='connecting',updated_at=? WHERE live=1 AND enabled=1", (stamp(),))
            keep = {r[0] for r in db.execute("SELECT id FROM events WHERE demo=0")}
        for p in self.store.media.iterdir():
            if re.fullmatch(r"[a-f0-9]{32}[.](mp4|jpg)", p.name) and p.stem not in keep:
                p.unlink()
        self.store.purge()
        self.phone.start()
        self.maintenance.start()

    def shutdown(self):
        self.halt.set()
        with self.lock:
            jobs = list(self.jobs.values())
            for job in jobs:
                job.stop.set()
        deadline = time.monotonic() + 12
        for t in [self.maintenance, *(j.thread for j in jobs)]:
            if t and t.is_alive():
                t.join(max(0, deadline - time.monotonic()))
        self.phone.stop()
        self.previews.clear()

    def _maintain(self):
        next_cleanup = time.monotonic()+60
        while not self.halt.is_set():
            try:
                rights = entitlement()
                limit = rights["camera_limit"] if rights["allowed"] else 0
                with self.lock:
                    with self.store.open() as db:
                        sources = db.execute("SELECT * FROM cameras WHERE enabled=1 ORDER BY created_at,id").fetchall()
                    for i, row in enumerate(sources):
                        cid = row["id"]
                        if i >= limit:
                            self.stop(cid)
                            if row["status"] != "blocked":
                                with self.store.open(True) as db:
                                    db.execute("""UPDATE cameras SET status='blocked', enabled=live,
                                                  updated_at=? WHERE id=? AND enabled=1""", (stamp(), cid))
                        elif row["live"] and cid not in self.jobs:
                            self.launch(row)
                if time.monotonic() >= next_cleanup:
                    self.store.purge()
                    with self.store.open(True) as db:
                        journey.prune(db)
                        db.execute("UPDATE events SET evidence='short' WHERE evidence='extending' AND created_at<?",
                                   (stamp(time.time()-30),))
                    next_cleanup = time.monotonic()+60
            except Exception:
                log.error("Camera supervision or cleanup failed. Check permissions and disk space.")
            self.halt.wait(5)

    def stop(self, cid):
        with self.lock:
            if cid in self.jobs:
                self.jobs[cid].stop.set()
            self.previews.pop(cid, None)

    def launch(self, camera, upload=None):
        with self.lock:
            if self.halt.is_set():
                return
            cid = camera["id"]
            if cid in self.jobs:
                # Reconfiguration waits for the previous decoder to exit before
                # the maintenance loop can attach a replacement.
                return
            job = Job()
            job.thread = threading.Thread(target=self._run, args=(camera, upload, job), daemon=True,
                                          name=f"camera-{cid[:8]}")
            self.jobs[cid] = job
            job.thread.start()

    def _run(self, row, upload, job):
        cid = row["id"]
        live = bool(row["live"])
        delay = 2
        last_seen = 0.0

        def status(value, finish=False):
            with self.lock:
                if job.stop.is_set():
                    return
                with self.store.open(True) as db:
                    db.execute("UPDATE cameras SET status=?, updated_at=?, enabled=? WHERE id=? AND enabled=1",
                               (value, stamp(), int(not finish), cid))
                if value in ("reconnecting","error"):
                    self.previews.pop(cid, None)

        def preview(image):
            nonlocal delay, last_seen
            with self.lock:
                if job.stop.is_set():
                    return
                self.previews[cid] = image
                delay = 2
                if time.monotonic() - last_seen > 10:
                    status("online" if live else "processing")
                    last_seen = time.monotonic()

        def publish(event):
            if job.stop.is_set():
                return
            if shutil.disk_usage(self.store.home).free < 512*1024*1024:
                raise OSError("Insufficient disk space")
            eid = uid()
            try:
                with self.lock:
                    if job.stop.is_set():
                        return
                    with self.store.open(True) as db:
                        camera = db.execute("SELECT name,focus FROM cameras WHERE id=? AND enabled=1", (cid,)).fetchone()
                        if not camera:
                            return
                        if camera["focus"] == "changes" and event["kind"] in ("zone_activity","rapid_activity"):
                            for k in ("poster","clip"):
                                Path(event[k]).unlink(missing_ok=True)
                            return
                        model = db.execute("SELECT model FROM settings").fetchone()[0]
                        priority = vision.priority(event["features"], json.loads(model)) if model and event["features"] else None
                        for key, ext in (("clip",".mp4"),("poster",".jpg")):
                            Path(event[key]).replace(self.store.media / (eid + ext))
                        when = stamp()
                        db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,
                                      offset,clip_start,features,priority,evidence,tag_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                   (eid, cid, camera[0], event["kind"], event["reason"], when,
                                    event["duration"], event["offset"], event.get("clip_start",0), json.dumps(event["features"]) if event["features"] else None,
                                    priority, "extending" if event.get("extending") else "saved", event.get("tag_id")))
                        chain=flow.record(db,eid,event,live,when)
                        state=chain or journey.describe(db,eid)
                        note=None
                        if chain and chain.get("alert"):
                            note=flow.message(db,self,chain)
                        elif not chain and (row["analysis"]=="standard" or state["priority"]!="normal"):
                            note=flow.message(db,self,state)
                        if note and note["id"]==eid:
                            note["created_at"]=when
            except Exception:
                self.store.remove_files(eid)
                raise
            if event["kind"]=="pilot_review":
                # Visible in the authenticated inbox on refresh, no delivery channel.
                return eid
            if note:
                self.alerts.emit(note)
                self.phone.wake()
            else:
                self.alerts.emit(dict(id=eid,kind=event["kind"],live=live,created_at=when,quiet=True))

            if event.get("extending"):
                def complete(new):
                    with self.lock,self.store.open(True) as db:
                        saved = db.execute("SELECT 1 FROM events WHERE id=?",(eid,)).fetchone()
                        if not saved:
                            return
                        Path(new["clip"]).replace(self.store.media/(eid+".mp4"))
                        db.execute("UPDATE events SET clip_start=?,duration=?,evidence='saved' WHERE id=?",
                                   (new["clip_start"],new["duration"],eid))
                return complete

        models=None
        try:
            source = self.store.cipher.decrypt(row["uri"]).decode() if live else str(upload)
            while not job.stop.is_set():
                try:
                    with tempfile.TemporaryDirectory(dir=self.store.work, prefix="camera-") as folder:
                        zone=json.loads(row["zone"])
                        mode=row["analysis"]
                        params={}
                        if mode in pilot_replay.MODES:
                            if live:
                                raise ValueError("Pilot replay requires a file.")
                            from .pilot import analyze
                            pilot_replay.Replay(self.store,row,source,folder,job.stop,publish).run(analyze)
                            status("complete",finish=True)
                            break
                        elif mode in markers.MODES:
                            params["cue_detector"]=markers.Markers(mode,zone)
                        elif mode in ("item_tracks","item_shelves"):
                            if live:
                                raise ValueError("Product tracking requires a short import.")
                            from . import item_tracks
                            # Match the CLI default. Installing pose must not change replay results.
                            params["cue_detector"]=item_tracks.Review(zone,models,shelves_only=mode=="item_shelves")
                        elif mode=="ensemble_ml":
                            if live:
                                raise ValueError("Lab review requires a short import.")
                            from . import lab_ensemble
                            params["cue_detector"]=lab_ensemble.Review()
                        elif mode=="temporal_ml":
                            if live:
                                raise ValueError("Lab review requires a short import.")
                            from . import temporal
                            params["cue_detector"]=temporal.Review()
                        elif mode=="placement_hint":
                            if live:
                                raise ValueError("Use a short import for untagged placement hints.")
                            params["cue_detector"]=placement.Review(zone)
                        elif mode=="interaction_ml":
                            if live:
                                raise ValueError("Lab review requires a short import.")
                            params["cue_detector"]=interaction_ml.Review()
                        elif mode=="shelf_ml":
                            params["cue_detector"]=shelf_ml.Review(zone,shelf_ml.load(behavior.folder()/"shelf-ml.json"))
                        elif mode!="standard":
                            if models is None:
                                models=behavior.Models()
                            params["cue_detector"]=behavior.Behavior(mode,zone,row["sensitivity"],models)
                        vision.run(source, live, zone, row["sensitivity"], Path(folder),
                                   job.stop, preview, publish, status, **params)
                    if not live:
                        status("complete", finish=True)
                        break
                except vision.VisionError:
                    if not live:
                        status("error", finish=True)
                        break
                if not job.stop.is_set():
                    status("reconnecting")
                    job.stop.wait(delay)
                    delay = min(60, delay*2)
        except Exception:
            log.error("Camera worker failed for %s. Check camera, codec, storage and permissions.", cid)
            status("error", finish=True)
        finally:
            if models is not None:
                models.close()
            if upload and (row["analysis"] not in pilot_replay.MODES or pilot_replay.private_upload(self.store,upload)):
                try:
                    Path(upload).unlink(missing_ok=True)
                except OSError:
                    log.error("Failed to remove a temporary upload. Check data directory permissions.")
            with self.lock:
                self.jobs.pop(cid, None)
