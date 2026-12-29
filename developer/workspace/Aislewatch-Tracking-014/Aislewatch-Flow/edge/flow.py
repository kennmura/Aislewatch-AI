"""Tie stored video, staff-confirmed actions, serialized marker sightings and POS lines."""
import hmac
import json
import os
import re
import time

from pydantic import BaseModel, ConfigDict, Field

from . import journey
from .db import stamp

TAG_ACTIONS = {"item_returned":"returned","basket_transfer":"basket",
               "checkout_seen":"checkout","exit_crossing":"exit"}


def migrate(db):
    journey.migrate(db)
    # One immutable record per callback, including suppressed and failed proposals.
    # An empty finished run is distinguishable from an interrupted or failed import.
    db.execute("""CREATE TABLE IF NOT EXISTS pilot_runs(
        camera_id TEXT PRIMARY KEY REFERENCES cameras(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL, boundary TEXT NOT NULL,
        duration_s REAL, callbacks INTEGER, reviews INTEGER,
        finished INTEGER NOT NULL DEFAULT 0 CHECK(finished IN (0,1)))""")
    db.execute("""CREATE TABLE IF NOT EXISTS pilot_observations(
        camera_id TEXT NOT NULL REFERENCES pilot_runs(camera_id) ON DELETE CASCADE,
        seq INTEGER NOT NULL, item TEXT NOT NULL, kind TEXT NOT NULL, source_seconds REAL NOT NULL,
        original TEXT NOT NULL, result TEXT NOT NULL,
        event_id TEXT UNIQUE REFERENCES events(id) ON DELETE CASCADE,
        inbox_ms REAL, PRIMARY KEY(camera_id,seq))""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS immutable_pilot_observations
        BEFORE UPDATE ON pilot_observations BEGIN SELECT RAISE(ABORT,'Immutable pilot evidence'); END""")
    db.execute("""CREATE TABLE IF NOT EXISTS product_tracks(
        event_id TEXT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
        proposal TEXT NOT NULL)""")
    for table, col, decl in [
        ("cameras","analysis","TEXT NOT NULL DEFAULT 'standard'"),
        ("events","evidence","TEXT NOT NULL DEFAULT 'saved'"),
        ("events","tag_id","INTEGER"),
    ]:
        if col not in [r[1] for r in db.execute("PRAGMA table_info("+table+")")]:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    db.execute("""CREATE TABLE IF NOT EXISTS unit_sightings(
        event_id TEXT PRIMARY KEY REFERENCES events ON DELETE CASCADE,
        primary_id TEXT NOT NULL REFERENCES events ON DELETE CASCADE)""")
    db.execute("CREATE INDEX IF NOT EXISTS sighting_primary ON unit_sightings(primary_id)")
    db.execute("CREATE INDEX IF NOT EXISTS unit_observations ON events(tag_id,created_at)")
    # The decoder cannot finish a window interrupted by a process restart.
    db.execute("UPDATE events SET evidence='short' WHERE evidence='extending'")


def details(db,eid):
    data=journey.describe(db,eid)
    proposal=db.execute("SELECT proposal FROM product_tracks WHERE event_id=?",(eid,)).fetchone()
    if proposal:
        data["proposal"]=json.loads(proposal[0])
    root=db.execute("SELECT primary_id FROM unit_sightings WHERE event_id=?",(eid,)).fetchone()
    root=root[0] if root else eid
    data["unit_root"]=root
    data["sightings"]=[dict(r) for r in db.execute("""SELECT e.id AS event_id,e.camera_name,e.kind,e.created_at,e.reason,e.offset
        FROM events e WHERE e.id=? OR e.id IN
        (SELECT event_id FROM unit_sightings WHERE primary_id=?) ORDER BY e.created_at,e.rowid""",(root,root))]
    if root!=eid:
        data["actions"]=[]
    return data


def record(db,eid,event,live,now):
    """Continue one unique tagged pickup, across live views or within one import."""
    journey.start(db,eid,event["kind"],live,now)
    if event["kind"] in ("item_track","pilot_review"):
        # Store only the review rectangle time series. Matching descriptors are ephemeral.
        keep=("id","start","end","points","source","destination","state","wrist_support","verified")
        if event["kind"]=="pilot_review":
            if live or event["track"]["verified"] is not False:
                raise ValueError("Pilot proposals must be unverified and offline.")
            keep+=("score",)
            cid,seq,original,started=event["pilot"]
            db.execute("""INSERT INTO pilot_observations(camera_id,seq,item,kind,source_seconds,
                          original,result,event_id,inbox_ms) VALUES(?,?,?,?,?,?,?,?,?)""",
                       (cid,seq,original["item_id"],original["kind"],original["seconds"],
                        json.dumps(original,allow_nan=False),"local_inbox",eid,
                        (time.monotonic()-started)*1000))
        summary={k:event["track"][k] for k in keep}
        db.execute("INSERT INTO product_tracks(event_id,proposal) VALUES(?,?)",
                   (eid,json.dumps(summary,allow_nan=False,separators=(",",":"))))
        return None
    tag=event.get("tag_id")
    action=TAG_ACTIONS.get(event["kind"])
    if type(tag) is not int or not 0 <= tag < 100 or not action:
        return None
    source = db.execute("""SELECT camera_id,offset,rowid FROM events
        WHERE id=? AND demo=0 AND tag_id=? AND kind=?""",(eid,tag,event["kind"])).fetchone()
    if not source:
        return None
    if live:
        scope = "e.created_at BETWEEN ? AND ?"
        bounds = (stamp(time.time()-1200),now)
    else:
        # Each import has a fresh camera ID. File time, never upload time, orders
        # observations. A direct adjacent-zone transfer can share a frame.
        scope = "e.camera_id=? AND e.offset BETWEEN ? AND ?"
        bounds = (source["camera_id"],source["offset"]-1200,source["offset"])
    # Location is deliberately absent from the matching key. Older completed
    # sales and returns cannot block a fresh pickup. Never fall back to an
    # earlier pickup if the latest one has already gone back on a shelf.
    latest = db.execute(f"""SELECT e.id,j.closed_reason,
            SUM(j.closed_reason IS NULL) OVER () AS open_count
        FROM events e JOIN journeys j ON j.event_id=e.id
        WHERE e.tag_id=? AND e.kind='item_removed' AND e.demo=0 AND j.live=?
            AND e.rowid<? AND {scope}
            AND NOT EXISTS(SELECT 1 FROM journey_links WHERE other_id=e.id)
        ORDER BY e.rowid DESC LIMIT 1""",(tag,int(live),source["rowid"],*bounds)).fetchone()
    if not latest or latest["closed_reason"] == "returned":
        return None
    # A paid path can still receive its own later exit or placement, provided no
    # other unresolved pickup for this same marker makes that association ambiguous.
    if latest["open_count"] != (1 if latest["closed_reason"] is None else 0):
        return None
    root=latest["id"]
    row=journey.describe(db,root)
    if row["stage"] == "closed":
        row=journey.settled_sighting(db,root,action,"Marker "+str(tag))
    elif action in row["actions"]:
        row=journey.change(db,root,action,"Marker "+str(tag),row["revision"])
    db.execute("INSERT INTO unit_sightings VALUES(?,?)",(eid,root))
    return row


def message(db, workers, data):
    """Schedule only open live notifications. All delivery happens after commit."""
    eid=data["event_id"]
    event=db.execute("SELECT kind,status FROM events WHERE id=?",(eid,)).fetchone()
    if event["kind"]=="pilot_review":
        return None
    if data["stage"]=="closed" or event["status"]!="pending" or data["linked_to"]:
        return None
    workers.phone.queue(db,eid,event["kind"],data["live"],priority=data["priority"])
    return dict(id=eid, live=data["live"], kind=event["kind"], created_at=stamp(),
                urgency=data["priority"],flow_rev=data["revision"])


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True,allow_inf_nan=False)
    revision:int=Field(ge=0)
    action:str=Field(max_length=20)
    sku:str|None=Field(None,max_length=64)
    item_ref:str|None=Field(None,max_length=64)
    other_id:str|None=Field(None,pattern=r"^[a-f0-9]{32}$")
    sync_seconds:float|None=None


class Sale(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    action:str=Field(pattern="^(paid|void)$")
    sku:str=Field(max_length=64)
    item_ref:str=Field(max_length=64)
    line_id:str=Field(max_length=96)


def register(api,storage,workers,signed_in):
    from fastapi import Depends, HTTPException, Request
    from fastapi.responses import JSONResponse
    secret=os.getenv("AISLEWATCH_POS_TOKEN","")
    valid=bool(re.fullmatch(r"[A-Za-z0-9_.~-]{32,180}",secret))

    @api.exception_handler(journey.JourneyError)
    async def invalid(_,exc):
        return JSONResponse({"detail":str(exc)},status_code=exc.status)

    def publish(note):
        if note:
            workers.alerts.emit(note)
            workers.phone.wake()

    @api.get("/api/events/{key}/journey")
    def get_journey(key:str,user=Depends(signed_in)):
        with storage.open() as db:
            db.execute("BEGIN")
            data=details(db,key)
            data["pos_configured"]=valid
            return data

    @api.post("/api/events/{key}/journey")
    def edit_journey(key:str,step:Step,user=Depends(signed_in)):
        if step.action in ("paid","bind","unbind","reopen","unlink","link") and user["role"]!="owner":
            raise HTTPException(403,"An owner must confirm this action.")
        with storage.open(True) as db:
            if db.execute("SELECT 1 FROM unit_sightings WHERE event_id=?", (key,)).fetchone():
                raise HTTPException(409,"Open the original unit observation to make this change.")
            if step.action=="link" and db.execute(
                "SELECT 1 FROM unit_sightings WHERE event_id=? OR primary_id=?", (step.other_id,step.other_id)).fetchone():
                raise HTTPException(409,"This clip is part of a tracked item sequence.")
            if step.action=="link" and db.execute(
                "SELECT 1 FROM events WHERE id IN (?,?) AND evidence='extending'",(key,step.other_id)).fetchone():
                raise HTTPException(409,"Wait for both clips to finish recording before aligning.")
            data=journey.change(db,key,actor=user["username"],**step.model_dump(exclude_none=True))
            note=message(db,workers,data) if data.get("alert") else None
            result=details(db,key)
            result["pos_configured"]=valid
        publish(note)
        return result

    @api.post("/api/pos")
    def pos(data:Sale,request:Request):
        header=request.headers.get("authorization","")
        if not valid:
            raise HTTPException(503,"POS adapter is disabled.")
        if ("origin" in request.headers or "cookie" in request.headers
                or len(request.headers.getlist("authorization"))!=1 or not hmac.compare_digest(
                header.encode(),("Bearer "+secret).encode())):
            raise HTTPException(403,"Local POS credentials required.")
        with storage.open(True) as db:
            result=journey.pos(db,actor="POS",**data.model_dump())
            note=message(db,workers,result) if result.get("alert") else None
        publish(note)
        return {k:result[k] for k in ("event_id","stage","revision","replayed")}
