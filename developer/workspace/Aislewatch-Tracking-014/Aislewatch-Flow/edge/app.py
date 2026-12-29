"""Local Aislewatch server. Run one worker, bound only to loopback."""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import csv
import hashlib
import io
import ipaddress
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import threading
import time
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import vision, behavior, flow, markers, journey, pilot_replay
from .db import ROOT, Storage, audit, matches, password_record, seed_demo, stamp, uid
from .entitlements import entitlement
from .workers import Supervisor
from .viewer import ViewerGateway

COOKIE = "aislewatch_sid"
MAX_BYTES = 256 * 1024**2
LIFETIME = 12*3600


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def trim(cls, val, info):
        if isinstance(val, str) and info.field_name not in ("password", "current_password"):
            val = val.strip()
            if "\x00" in val:
                raise ValueError("Invalid text")
        return val


class Login(Command):
    username: str = Field(pattern=r"^[a-zA-Z0-9._@+\-]{3,64}$")
    password: str = Field(min_length=1, max_length=128)


class Setup(Login):
    password: str = Field(min_length=12, max_length=128)
    name: str = Field(min_length=1, max_length=80)
    store: str = Field(min_length=1, max_length=80)
    demo: bool = False


class Member(Login):
    password: str = Field(min_length=12, max_length=128)
    name: str = Field(min_length=1, max_length=80)
    role: str = Field(pattern="^(owner|reviewer)$")


class Password(Command):
    current_password: str = Field(max_length=128)
    password: str = Field(min_length=12, max_length=128)


class Settings(Command):
    store: str | None = Field(None, min_length=1, max_length=80)
    retention_days: int | None = Field(None, ge=1, le=90)


class Review(Command):
    status: str = Field(pattern="^(pending|flagged|dismissed|uncertain)$")
    notes: str = Field("", max_length=2000)
    revision: int | None = Field(None, ge=0)


def validate_mode(mode,zone,*,live=True):
    if mode in pilot_replay.MODES:
        if live or not behavior.available()["tags"]:
            raise HTTPException(422,"Experimental replay requires a local import with OpenCV.")
        try:
            pilot_replay.calibration(mode,zone)
        except (ValueError,TypeError,OverflowError) as exc:
            raise HTTPException(422,"Draw one to five separate shelves and the selected basket.") from exc
        return
    if mode not in behavior.MODES:
        raise HTTPException(422, "Unknown detection mode.")
    if mode not in ("tag_route","placement_hint","item_tracks","item_shelves") and len(zone) != 4:
        raise HTTPException(422, "Use exactly one watch area for this mode.")
    if mode in markers.MODES:
        if mode == "tag_route" and not markers.valid_route(zone):
            raise HTTPException(422,"Draw one to five separate shelves and one fixed basket. Rectangles cannot overlap.")
        if mode != "tag_route" and not markers.valid_zone(zone):
            raise HTTPException(422, "Connect in standard mode first. Draw a smaller marker zone in Edit camera.")
        if not markers.available():
            raise HTTPException(422,"Install the optional vision packages before selecting marker tracking.")
    elif mode in ("item_tracks","item_shelves"):
        if live or not behavior.available()["tags"]:
            raise HTTPException(422,"Use a short import with OpenCV installed for product tracking.")
        if mode=="item_tracks" and not markers.valid_route(zone):
            raise HTTPException(422,"Draw up to five separate shelves and one fixed basket.")
        if mode=="item_shelves" and (len(zone)>20 or not (
                markers.valid_zone(zone) if len(zone)==4 else markers.valid_route(zone))):
            raise HTTPException(422,"Choose one to five separate shelf rectangles.")
    elif mode=="placement_hint":
        if live or not markers.valid_route(zone):
            raise HTTPException(422,"Import one clip and draw separate shelves and one fixed basket.")
        if not behavior.available()["tags"]:
            raise HTTPException(422,"Install OpenCV first. See docs/VALIDATION.md.")
    elif mode in ("interaction_ml","temporal_ml","ensemble_ml"):
        if live or list(zone) != [0,0,1,1]:
            raise HTTPException(422,"Import a full-frame lab clip for this mode.")
        if not behavior.available().get(mode):
            raise HTTPException(422,"Install OpenCV and keep the bundled lab weights. See docs/VALIDATION.md.")
    elif mode=="shelf_ml":
        if not behavior.available().get("shelf_ml"):
            raise HTTPException(422,"Install the local shelf model first. See docs/ACCURACY.md.")
        if list(zone)==[0,0,1,1]:
            raise HTTPException(422,"Draw a watch area smaller than the full frame.")
    elif mode!="standard":
        if not behavior.available()["pose"]:
            raise HTTPException(422,"Run Setup-Vision first to install local pose detection.")
        if mode=="wrist_fit" and not behavior.available().get("wrist_fit"):
            raise HTTPException(422,"Install a fitted wrist model first. See docs/ACCURACY.md.")
        if mode in ("sequence","wrist_path","wrist_fit","checkout","exit") and list(zone)==[0,0,1,1]:
            raise HTTPException(422, "Draw a watch area smaller than the full frame.")


class CameraPatch(Command):
    analysis: str | None = None
    name: str | None = Field(None, min_length=1, max_length=80)
    location: str | None = Field(None, max_length=80)
    zone: list[float] | None = None
    sensitivity: int | None = Field(None, ge=1, le=100)
    focus: str | None = Field(None, pattern="^(all|changes)$")

    @field_validator("zone")
    @classmethod
    def valid_zone(cls, z):
        if z is not None:
            if len(z) not in range(4, 4*(markers.MAX_SHELVES+1)+1, 4):
                raise ValueError("Expected x,y,w,h for each area.")
            for index in range(0,len(z),4):
                x, y, w, h = z[index:index+4]
                if not (x >= 0 and y >= 0 and w >= .05 and h >= .05 and
                        x+w <= 1.0000001 and y+h <= 1.0000001):
                    raise ValueError("Invalid zone")
        return z


class NewCamera(CameraPatch):
    analysis: str = "standard"
    name: str = Field(min_length=1, max_length=80)
    location: str = Field("", max_length=80)
    zone: list[float] = [0, 0, 1, 1]
    sensitivity: int = Field(50, ge=1, le=100)
    focus: str = Field("all", pattern="^(all|changes)$")
    url: str = Field(min_length=1, max_length=2048)


def check_uri(uri):
    try:
        parts = urlsplit(uri)
        host = parts.hostname
        allowed = ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")
        if (parts.scheme == "rtsp" and uri.startswith("rtsp://") and not parts.fragment
                and all(32 < ord(c) < 127 and c not in ("'", chr(92)) for c in uri)
                and parts.netloc.count("@") <= 1
                and (parts.port is None or 1 <= parts.port <= 65535)
                and any(ipaddress.IPv4Address(host) in ipaddress.IPv4Network(net) for net in allowed)):
            return
    except (ValueError, TypeError):
        pass
    raise HTTPException(400, "Use an authorized rtsp:// URL with a private LAN IPv4 address.")


def public_camera(row):
    result = dict(row)
    result.pop("uri", None)
    result["zone"] = json.loads(row["zone"])
    for k in ("live", "demo", "enabled"):
        result[k] = bool(row[k])
    return result


def public_event(row):
    result = dict(row)
    result.pop("features", None)
    result["demo"] = bool(row["demo"])
    return result


def get_row(db, table, key):
    row = db.execute(f"SELECT * FROM {table} WHERE id=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404, "Record not found.")
    return row


def digest(request):
    return hashlib.sha256(request.cookies.get(COOKIE, "").encode()).hexdigest()


def create_app(home=None):
    storage = Storage(home or os.environ.get("AISLEWATCH_HOME") or Path.home()/".aislewatch")
    workers = Supervisor(storage)
    attempts = defaultdict(deque)
    auth_lock = threading.Lock()
    dummy = password_record(secrets.token_urlsafe(20))

    @asynccontextmanager
    async def lifespan(_):
        with storage.exclusive():
            marker = storage.home / ".managed"
            if "AISLEWATCH_CONTROL_URL" in os.environ or "AISLEWATCH_DEVICE_TOKEN" in os.environ:
                marker.touch(mode=0o600, exist_ok=True)
            elif marker.exists():
                raise RuntimeError("Managed store configuration missing. Restore both managed settings.")
            storage.initialize()
            with storage.open(True) as db:
                flow.migrate(db)
            workers.startup()
            try:
                yield
            finally:
                workers.shutdown()

    api = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    api.state.storage = storage
    api.state.workers = workers

    @api.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        # Never echo a bad password or RTSP URL in a validation response.
        field = str(exc.errors()[0]["loc"][-1])
        if field not in {"password","username","name","store","zone","location","url","sensitivity",
                         "notes","role","file","status","retention_days","revision"}:
            field = "request"
        return JSONResponse({"detail": f"Please check the {field.replace('_',' ')}."}, status_code=422)

    @api.middleware("http")
    async def local_access(request, call_next):
        host = request.headers.get("host", "").lower()
        if not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?", host):
            return JSONResponse({"detail": "Use the local dashboard."}, 403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Cross-site access denied."}, 403)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if request.headers.get("x-aislewatch") != "1" or (origin and origin != f"{request.url.scheme}://{host}"):
                return JSONResponse({"detail": "Use the local dashboard."}, 403)
            limit = MAX_BYTES + 32768 if request.url.path == "/api/upload" else 32768
            length = request.headers.get("content-length", "0")
            if not length.isdecimal() or len(length) > 12 or int(length) > limit or request.headers.get("transfer-encoding"):
                return JSONResponse({"detail": "Request exceeds size limit or is missing a fixed length."}, 413)
            # Check role before parsing potentially large multipart attachments.
            if request.url.path.rstrip("/") == "/api/upload":
                from starlette.concurrency import run_in_threadpool
                actor = await run_in_threadpool(lookup, request)
                if not actor or actor["role"] != "owner":
                    return JSONResponse({"detail":"Owner access required."}, 403 if actor else 401)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
            "media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        return response

    @api.get("/")
    def index():
        return FileResponse(ROOT / "web" / "index.html")

    mimetypes.add_type("text/javascript", ".js")
    api.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

    def lookup(request: Request):
        with storage.open() as db:
            row = db.execute("""SELECT u.id,u.username,u.name,u.role FROM users u JOIN sessions s
                                ON s.user_id=u.id WHERE s.digest=? AND s.expires>?""",
                             (digest(request), time.time())).fetchone()
            return dict(row) if row else None

    def signed_in(user=Depends(lookup)):
        if not user:
            raise HTTPException(401, "Sign in to continue.")
        return user

    def owner(user=Depends(signed_in)):
        if user["role"] != "owner":
            raise HTTPException(403, "Owner access required.")
        return user

    def throttle(request):
        source = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with auth_lock:
            queue = attempts[source]
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= 12:
                raise HTTPException(429, "Too many attempts. Wait a minute.")
            queue.append(now)

    def create_session(db, user, request):
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM sessions WHERE digest=?", (digest(request),))
        db.execute("INSERT INTO sessions VALUES(?,?,?)",
                   (hashlib.sha256(token.encode()).hexdigest(), user["id"], time.time()+LIFETIME))
        settings = db.execute("SELECT store,demo FROM settings").fetchone()
        result = JSONResponse({"user": {k:user[k] for k in ("id","username","name","role")},
                               "store": settings["store"], "demo": bool(settings["demo"]), "setup_required":False})
        result.set_cookie(COOKIE, token, max_age=LIFETIME, httponly=True,
                          secure=request.url.scheme == "https", samesite="strict")
        return result

    def add_user(db, data, role):
        key = uid()
        try:
            db.execute("INSERT INTO users VALUES(?,?,?,?,?,?)",
                       (key, data.username.lower(), data.name, role, password_record(data.password), stamp()))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Username is already taken.") from None
        return get_row(db, "users", key)

    @api.get("/api/session")
    def session(user=Depends(lookup)):
        with storage.open() as db:
            settings = db.execute("SELECT * FROM settings").fetchone()
            required = db.execute("SELECT 1 FROM users LIMIT 1").fetchone() is None
            return {"user":user, "setup_required":required, "store":settings["store"] if user else "",
                    "demo":bool(settings["demo"]) if user else False}

    @api.post("/api/setup")
    def setup(data: Setup, request: Request):
        with storage.open(True) as db:
            if db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                raise HTTPException(409, "Already set up. Sign in instead.")
            user = add_user(db, data, "owner")
            db.execute("UPDATE settings SET store=?", (data.store,))
            if data.demo:
                try:
                    seed_demo(db, data.username.lower())
                except FileNotFoundError:
                    raise HTTPException(400, "Sample files unavailable. Set up without samples.") from None
            audit(db, user["username"], "Set up store")
            return create_session(db, user, request)

    @api.post("/api/login")
    def login(data: Login, request: Request):
        throttle(request)
        with storage.open(True) as db:
            user = db.execute("SELECT * FROM users WHERE username=?", (data.username.lower(),)).fetchone()
            ok = matches(data.password, user["password_hash"] if user else dummy)
            if not ok or not user:
                raise HTTPException(401, "Invalid username or password.")
            audit(db, user["username"], "Signed in")
            return create_session(db, user, request)

    @api.post("/api/logout")
    def logout(request: Request, user=Depends(signed_in)):
        with storage.open(True) as db:
            db.execute("DELETE FROM sessions WHERE digest=?", (digest(request),))
            audit(db, user["username"], "Signed out")
        response = JSONResponse({"ok":True})
        response.delete_cookie(COOKIE)
        return response

    @api.post("/api/password")
    def change_password(data: Password, request: Request, user=Depends(signed_in)):
        throttle(request)
        with storage.open(True) as db:
            previous = get_row(db, "users", user["id"])["password_hash"]
            if not matches(data.current_password, previous):
                raise HTTPException(400, "Current password does not match.")
            db.execute("UPDATE users SET password_hash=? WHERE id=?", (password_record(data.password),user["id"]))
            db.execute("DELETE FROM sessions WHERE user_id=?", (user["id"],))
            audit(db, user["username"], "Changed password")
            return create_session(db, user, request)

    flow.register(api,storage,workers,signed_in)

    @api.get("/api/alerts")
    async def alerts(request: Request, user=Depends(owner)):
        return StreamingResponse(workers.alerts.subscribe(request, user, lookup),
                                 media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    @api.get("/api/alerts/sample")
    def sample_clip(user=Depends(signed_in)):
        return FileResponse(ROOT / "samples" / "shelf-test.mp4", media_type="video/mp4")

    @api.get("/api/alerts/status")
    def alert_status(user=Depends(owner)):
        return workers.phone.status()

    @api.post("/api/alerts/phone-test")
    def phone_test(user=Depends(owner)):
        result = workers.phone.test()
        with storage.open(True) as db:
            audit(db, user["username"], "Tested phone alerts", result["outcome"])
        return result

    @api.get("/api/team")
    def team(user=Depends(owner)):
        with storage.open() as db:
            return [dict(row) for row in db.execute("SELECT id,username,name,role,created_at FROM users ORDER BY created_at")]

    @api.post("/api/team")
    def invite(data: Member, user=Depends(owner)):
        with storage.open(True) as db:
            row = add_user(db, data, data.role)
            audit(db, user["username"], "Added "+data.role,row["username"])
            return {k:row[k] for k in ("id","name","username","role","created_at")}

    @api.delete("/api/team/{key}")
    def remove_member(key: str, user=Depends(owner)):
        if key == user["id"]:
            raise HTTPException(400, "You cannot remove your own account.")
        with storage.open(True) as db:
            member = get_row(db, "users", key)
            db.execute("DELETE FROM users WHERE id=?", (key,))
            audit(db, user["username"], "Removed account", member["username"])
        return {"ok":True}

    @api.get("/api/audit")
    def history(user=Depends(owner)):
        with storage.open() as db:
            return [dict(row) for row in db.execute("SELECT * FROM audit ORDER BY id DESC LIMIT 500")]

    @api.patch("/api/settings")
    def settings(data: Settings, user=Depends(owner)):
        with storage.open(True) as db:
            db.execute("UPDATE settings SET store=COALESCE(?,store),retention_days=COALESCE(?,retention_days)",
                       (data.store,data.retention_days))
            audit(db, user["username"], "Updated store settings")
        storage.purge()
        return {"ok":True}

    @api.post("/api/clear-demo")
    def clear_demo(user=Depends(owner)):
        with storage.open(True) as db:
            db.execute("DELETE FROM events WHERE demo=1")
            db.execute("DELETE FROM cameras WHERE demo=1")
            db.execute("UPDATE settings SET demo=0")
            audit(db, user["username"], "Cleared sample data")
        return {"ok":True}

    @api.get("/api/state")
    def state(user=Depends(signed_in)):
        rights = entitlement()
        with storage.open() as db:
            db.execute("BEGIN")
            cfg = db.execute("SELECT * FROM settings").fetchone()
            cameras = [public_camera(r) for r in db.execute("SELECT * FROM cameras ORDER BY created_at,id")]
            for cam in cameras:
                cam["preview_ready"]=bool(cam["demo"] or cam["id"] in workers.previews)
            events = [public_event(r) for r in db.execute(f"""SELECT e.*,j.stage,j.priority AS urgency,j.revision AS flow_rev,j.closed_reason,
                {journey.DISPOSITION_SQL},
                j.live AS live,j.exit_seen,
                (SELECT analysis FROM cameras WHERE id=e.camera_id) AS mode,(SELECT primary_id FROM unit_sightings WHERE event_id=e.id) AS unit_root,
                (SELECT event_id FROM journey_links WHERE other_id=e.id) AS linked_to
                FROM events e LEFT JOIN journeys j ON e.id=j.event_id ORDER BY e.created_at DESC,e.id DESC LIMIT 1000""")]
            total = db.execute("SELECT count(*) FROM events").fetchone()[0]
            labels = dict(db.execute("""SELECT status,count(*) FROM events WHERE demo=0 AND features IS NOT NULL
                                        AND status IN ('dismissed','flagged') GROUP BY status"""))
        return {"store":cfg["store"], "demo":bool(cfg["demo"]), "retention_days":cfg["retention_days"],
                "model_trained":cfg["model"] is not None, "training_examples":sum(labels.values()),
                "flagged_examples":labels.get("flagged", 0), "dismissed_examples":labels.get("dismissed",0),
                "cameras":cameras, "total_events":total, "events":events, "entitlement":rights,"systems":behavior.available()}

    def require_capacity(db, rights):
        if not rights["allowed"]:
            raise HTTPException(403, "New processing is unavailable. Check the device subscription.")
        used = db.execute("SELECT count(*) FROM cameras WHERE enabled=1").fetchone()[0]
        if used >= rights["camera_limit"]:
            raise HTTPException(409, "Camera limit reached. Stop another source first.")

    def add_camera(data, user, upload=None, boundary=None):
        rights = entitlement()
        live = upload is None
        validate_mode(data.analysis,data.zone,live=live)
        if data.analysis in pilot_replay.MODES:
            try:
                pilot_replay.calibration(data.analysis,data.zone,boundary)
            except (ValueError,TypeError,OverflowError):
                raise HTTPException(422,"Mark a separate coverage boundary or leave it blank.") from None
        elif boundary is not None:
            raise HTTPException(422,"Coverage boundaries are available only in experimental replay.")
        cid = uid()
        now = stamp()
        with workers.lock:
            with storage.open(True) as db:
                require_capacity(db, rights)
                uri = storage.cipher.encrypt(data.url.encode()) if live else None
                db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,focus,live,enabled,status,created_at,updated_at,analysis)
                              VALUES(?,?,?,?,?,?,?,?,1,?,?,?,?)""",
                           (cid, data.name, data.location, uri, json.dumps(data.zone), data.sensitivity, data.focus,
                            int(live), "connecting" if live else "processing", now, now, data.analysis))
                if data.analysis in pilot_replay.MODES:
                    db.execute("INSERT INTO pilot_runs(camera_id,created_at,boundary) VALUES(?,?,?)",
                               (cid,now,json.dumps(boundary,allow_nan=False)))
                row = get_row(db,"cameras",cid)
                audit(db, user["username"], "Connected camera" if live else "Imported recording", cid)
            workers.launch(row, upload)
        return public_camera(row)

    @api.post("/api/cameras")
    def camera(data: NewCamera, user=Depends(owner)):
        check_uri(data.url)
        return add_camera(data, user)

    @api.post("/api/upload")
    def upload(file: UploadFile = File(...), name: str = Form(...), location: str = Form(""),
               boundary: str = Form("null"),
               zone: str = Form("[0,0,1,1]"), sensitivity: int = Form(50), focus: str = Form("all"), analysis:str=Form("standard"), user=Depends(owner)):
        try:
            data = NewCamera(name=name,location=location,zone=json.loads(zone),sensitivity=sensitivity,focus=focus,analysis=analysis,url="file")
            coverage=json.loads(boundary)
        except (ValueError, RecursionError):
            raise HTTPException(422, "Check the name, location, sensitivity and selected zone.") from None
        if file.size is None or not (0 < file.size <= MAX_BYTES):
            raise HTTPException(413, "Provide a non-empty video up to 256 MiB.")
        if shutil.disk_usage(storage.home).free < file.size + 512*1024**2:
            raise HTTPException(507, "Free more disk space before importing a recording.")
        source = storage.work / ("upload-" + uid())
        try:
            with source.open("xb") as dest:
                shutil.copyfileobj(file.file, dest, length=1024*1024)
            return add_camera(data, user, upload=source, boundary=coverage)
        except BaseException:
            source.unlink(missing_ok=True)
            raise

    @api.get("/api/cameras/{key}/pilot")
    def pilot_audit(key: str, user=Depends(owner)):
        # Summaries only. Keep the raw event ledger separate from staff decisions.
        with storage.open() as db:
            db.execute("BEGIN")
            run = db.execute("""SELECT finished, duration_s, callbacks, reviews, boundary
                                FROM pilot_runs WHERE camera_id=? AND created_at>=?""",
                             (key, journey.retention_cutoff(db))).fetchone()
            if run is None:
                raise HTTPException(404,"Replay unavailable or expired.")
            def counts(column):
                return dict(db.execute(f"""SELECT {column},COUNT(*) FROM pilot_observations
                                          WHERE camera_id=? GROUP BY {column}""",(key,)))
            return {**dict(run), "boundary":json.loads(run["boundary"]),
                    "kinds":counts("kind"), "outcomes":counts("result")}

    @api.get("/api/cameras/{key}/preview")
    def preview(key:str, user=Depends(signed_in)):
        with storage.open() as db:
            row = get_row(db,"cameras",key)
        if row["demo"]:
            return FileResponse(ROOT / "samples" / "shelf-test.jpg")
        frame = workers.previews.get(key)
        if frame is None:
            raise HTTPException(404, "No preview available yet.")
        return Response(frame, media_type="image/jpeg")

    def check_live(row):
        if row["demo"] or not row["live"]:
            raise HTTPException(400, "Only live cameras can be reconfigured or restarted.")

    @api.patch("/api/cameras/{key}")
    def edit_camera(key:str, data: CameraPatch, user=Depends(owner)):
        changed = data.model_dump(exclude_none=True)
        if "zone" in changed:
            changed["zone"] = json.dumps(changed["zone"])
        with workers.lock:
            with storage.open(True) as db:
                row = get_row(db,"cameras",key)
                check_live(row)
                validate_mode(changed.get("analysis",row["analysis"]),json.loads(changed.get("zone",row["zone"])))
                restart = bool(row["enabled"] and {"zone","sensitivity","analysis"}.intersection(changed))
                if restart:
                    changed["status"] = "connecting"
                changed["updated_at"] = stamp()
                columns = ", ".join(f"{k}=?" for k in changed)
                db.execute(f"UPDATE cameras SET {columns} WHERE id=?", [*changed.values(),key])
                audit(db,user["username"],"Updated camera",key)
                result = public_camera(get_row(db,"cameras",key))
            if restart:
                workers.stop(key)
        return result

    @api.post("/api/cameras/{key}/start")
    def start_camera(key:str,user=Depends(owner)):
        rights = entitlement()
        with workers.lock:
            with storage.open(True) as db:
                row = get_row(db,"cameras",key)
                check_live(row)
                if row["enabled"]:
                    return public_camera(row)
                require_capacity(db,rights)
                db.execute("UPDATE cameras SET enabled=1,status='connecting',updated_at=? WHERE id=?", (stamp(),key))
                row = get_row(db,"cameras",key)
                audit(db,user["username"],"Started camera",key)
            workers.launch(row)
        return public_camera(row)

    @api.post("/api/cameras/{key}/stop")
    def stop_camera(key:str,user=Depends(owner)):
        with workers.lock:
            with storage.open(True) as db:
                row = get_row(db,"cameras",key)
                if not row["enabled"]:
                    return public_camera(row)
                db.execute("UPDATE cameras SET enabled=0,status=?,updated_at=? WHERE id=?",
                           ("paused" if row["live"] else "canceled", stamp(),key))
                audit(db,user["username"],"Stopped processing",key)
                result = public_camera(get_row(db,"cameras",key))
            workers.stop(key)
        return result

    @api.delete("/api/cameras/{key}")
    def remove_camera(key:str,user=Depends(owner)):
        with workers.lock:
            with storage.open(True) as db:
                if get_row(db,"cameras",key)["demo"]:
                    raise HTTPException(400, "Use Clear sample data to remove sample cameras.")
                db.execute("DELETE FROM cameras WHERE id=?", (key,))
                audit(db,user["username"],"Removed camera",key)
            workers.stop(key)
        return {"ok":True}

    @api.get("/api/events/{key}")
    def event_detail(key:str, user=Depends(signed_in)):
        with storage.open() as db:
            return public_event(get_row(db, "events", key))

    @api.get("/api/events/{key}/clip")
    @api.get("/api/events/{key}/poster")
    def media(key:str, request:Request, user=Depends(signed_in)):
        clip = request.url.path.endswith("/clip")
        ext = ".mp4" if clip else ".jpg"
        with storage.open(write=clip) as db:
            row = get_row(db,"events",key)
            if row["demo"]:
                source = ROOT / "samples" / ("shelf-test" + ext)
            else:
                source = storage.media / (row["id"] + ext)
            if not source.is_file():
                raise HTTPException(410,"Media no longer available.")
            if clip:
                audit(db,user["username"],"Accessed event clip",key)
        return FileResponse(source)

    @api.post("/api/events/{key}/review")
    def review(key:str,data:Review,user=Depends(signed_in)):
        with storage.open(True) as db:
            row = get_row(db,"events",key)
            if data.revision is not None and data.revision != row["revision"]:
                raise HTTPException(409,"Another reviewer updated this event. Refresh to see the latest decision.")
            db.execute("""UPDATE events SET status=?,notes=?,reviewer=?,reviewed_at=?,revision=revision+1
                          WHERE id=?""",(data.status,data.notes,user["name"],stamp(),key))
            if not row["demo"] and row["status"] in ("flagged","dismissed") and row["status"] != data.status:
                db.execute("UPDATE settings SET model=NULL")
                db.execute("UPDATE events SET priority=NULL")
            audit(db,user["username"],f"Marked event {data.status}",key)
            return public_event(get_row(db,"events",key))

    @api.delete("/api/events/{key}")
    def delete(key:str, user=Depends(owner)):
        with storage.open(True) as db:
            row = get_row(db,"events",key)
            db.execute("DELETE FROM events WHERE id=?", (key,))
            if not row["demo"] and row["status"] in ("flagged","dismissed"):
                db.execute("UPDATE settings SET model=NULL")
                db.execute("UPDATE events SET priority=NULL")
            audit(db,user["username"],"Deleted event",key)
        storage.remove_files(key)
        return {"ok":True}

    @api.post("/api/train")
    def train(user=Depends(owner)):
        with storage.open(True) as db:
            rows = db.execute("SELECT id,status,features FROM events WHERE demo=0 AND features IS NOT NULL").fetchall()
            labels = [(json.loads(r["features"]),int(r["status"]=="flagged"))
                      for r in rows if r["status"] in ("flagged","dismissed")]
            model = vision.train(labels)
            if model:
                db.execute("UPDATE settings SET model=?", (json.dumps(model),))
                db.executemany("UPDATE events SET priority=? WHERE id=?",
                               [(vision.priority(json.loads(r["features"]),model),r["id"]) for r in rows])
                audit(db,user["username"],"Trained review ranking",f"{len(labels)} labels")
            return {"trained":bool(model),"examples":len(labels)}

    @api.get("/api/export.csv")
    def export_events(user=Depends(owner)):
        def safe_cell(value):
            if isinstance(value,str) and value.lstrip().startswith(("=", "+", "-", "@", "＝","＋","－","＠")):
                return "'"+value
            return value

        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        columns = ("id","created_at","camera_id","camera_name","demo","kind","reason","duration","offset","clip_start",
                   "status","notes","reviewer","reviewed_at","priority")
        writer.writerow(columns)
        with storage.open(True) as db:
            for row in db.execute("SELECT * FROM events ORDER BY created_at DESC,id DESC"):
                writer.writerow([safe_cell(row[k]) for k in columns])
            audit(db,user["username"],"Exported event log")
        return Response(content=buf.getvalue().encode("utf-8-sig"),media_type="text/csv",
                        headers={"Content-Disposition":'attachment; filename="aislewatch-events.csv"'})

    api.add_middleware(ViewerGateway, storage=storage,
                       origin=workers.phone.origin if workers.phone.configured else "")
    return api


app = create_app()
