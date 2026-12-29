"""Optional private HTTPS viewer. No access to the dashboard or administration API."""
from collections import deque
import hashlib
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers, MutableHeaders

from .db import ROOT, audit, matches, password_record

COOKIE = "__Host-aislewatch_view"
LIFETIME = 15 * 60
ASSETS = {"viewer.js", "viewer.css", "mark.svg", "Inter_400Regular.ttf", "Inter_700Bold.ttf"}
POLICY = {
    "Cache-Control": "private, no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; font-src 'self'; media-src 'self'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    ),
}


class ViewerGateway:
    """Dispatch only exact, independently configured viewer origins. No forwarded IP trust."""
    def __init__(self, app, storage, origin=""):
        self.app = app
        self.origin = origin or ""
        self.host = urlsplit(self.origin).netloc
        if self.origin and (self.origin != "https://" + self.host or not self.host or
                            urlsplit(self.origin).hostname in {"localhost", "127.0.0.1", "::1"}):
            raise ValueError("Private viewer requires a distinct canonical HTTPS origin.")
        self.viewer = make_viewer(storage) if self.origin else None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        if len(hosts) == 1 and not any(h in headers for h in (
            "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto"
        )) and hosts[0].lower() != self.host:
            return await self.app(scope, receive, send)
        peer = scope.get("client")
        origin = headers.getlist("origin")
        method = scope["method"]
        ok = (
            self.viewer and peer and peer[0] in ("127.0.0.1", "::1")
            and len(hosts) == 1 and hosts[0].lower() == self.host
            and headers.getlist("x-forwarded-proto") == ["https"]
            and (not origin or origin == [self.origin])
            and (scope["path"] == "/" or headers.get("sec-fetch-site", "same-origin") == "same-origin")
        )
        if method == "POST":
            length = headers.get("content-length", "")
            ok = (ok and origin == [self.origin] and headers.getlist("x-aislewatch") == ["1"]
                  and "transfer-encoding" not in headers and length.isascii()
                  and length.isdigit() and len(length) <= 5 and int(length) <= 4096)
        if not ok or method not in {"GET", "HEAD", "POST"}:
            return await JSONResponse({"detail": "Private access required."}, 403, headers=POLICY)(
                scope, receive, send)

        async def secured(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(POLICY)
            await send(message)

        await self.viewer({**scope, "scheme":"https"}, receive, secured)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=1, max_length=128)


def token_digest(token):
    # Desktop and mobile cookies must remain mutually unusable even with a shared sessions table.
    return "viewer:" + hashlib.sha256(token.encode()).hexdigest()


def make_viewer(storage):
    viewer = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    attempts = deque()
    guard = threading.Lock()
    dummy = password_record(secrets.token_urlsafe(32))

    @viewer.exception_handler(RequestValidationError)
    async def invalid(_, __):
        return JSONResponse({"detail":"Check your login details."}, 422)

    @viewer.get("/")
    def index():
        return FileResponse(ROOT / "web/viewer.html")

    @viewer.get("/viewer/assets/{name}")
    def asset(name: str):
        if name not in ASSETS:
            raise HTTPException(404)
        return FileResponse(ROOT / "web" / name,
                            media_type="text/javascript" if name.endswith(".js") else None)

    @viewer.post("/viewer/login")
    def login(data: Credentials, request: Request):
        with guard:
            now = time.monotonic()
            while attempts and attempts[0] <= now - 60:
                attempts.popleft()
            if len(attempts) >= 10:
                raise HTTPException(429, "Too many attempts. Wait a minute.")
            attempts.append(now)
        with storage.open() as db:
            row = db.execute("SELECT * FROM users WHERE username=? AND role='owner'",
                             (data.username.strip().lower(),)).fetchone()
        if not matches(data.password, row["password_hash"] if row else dummy) or not row:
            raise HTTPException(401, "Check your owner username and password.")
        token = secrets.token_urlsafe(32)
        with storage.open(True) as db:
            if not db.execute("SELECT 1 FROM users WHERE id=? AND role='owner' AND password_hash=?",
                              (row["id"], row["password_hash"])).fetchone():
                raise HTTPException(401, "Sign in again.")
            db.execute("DELETE FROM sessions WHERE digest=?", (token_digest(request.cookies.get(COOKIE, "")),))
            db.execute("INSERT INTO sessions VALUES(?,?,?)",
                       (token_digest(token), row["id"], time.time() + LIFETIME))
            audit(db, row["username"], "Signed in to phone viewer")
        res = JSONResponse({"ok":True})
        res.set_cookie(COOKIE, token, secure=True, httponly=True, samesite="strict",
                       max_age=LIFETIME, path="/")
        return res

    @viewer.post("/viewer/logout")
    def logout(request: Request):
        with storage.open(True) as db:
            db.execute("DELETE FROM sessions WHERE digest=?", (token_digest(request.cookies.get(COOKIE, "")),))
        res = JSONResponse({"ok":True})
        res.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict", path="/")
        return res

    @viewer.get("/viewer/events/{key}/clip")
    @viewer.get("/viewer/events/{key}")
    def view(key: str, request: Request):
        clip = request.url.path.endswith("/clip")
        with storage.open(write=clip) as db:
            owner = db.execute("""SELECT u.username, s.expires FROM users u JOIN sessions s ON u.id=s.user_id
                                WHERE s.digest=? AND s.expires>? AND u.role='owner'""",
                               (token_digest(request.cookies.get(COOKIE, "")), time.time())).fetchone()
            if not owner:
                raise HTTPException(401, "Sign in as an owner.")
            if key == "test":
                source = ROOT / "samples/shelf-test.mp4"
                info = {"camera_name":"Synthetic shelf test", "created_at":None,
                        "reason":"This is an eight-second sample recording. No customer footage is shown."}
            elif re.fullmatch("[a-f0-9]{32}", key):
                row = db.execute("SELECT camera_name, created_at, reason FROM events WHERE id=? AND demo=0",
                                 (key,)).fetchone()
                if not row:
                    raise HTTPException(404, "Event unavailable or expired.")
                source = storage.media / (key + ".mp4")
                info = dict(row)
                # Linked video is fetched only by the same authenticated owner.
                if not clip:
                    views = [dict(r) for r in db.execute("""SELECT e.id,e.camera_name FROM events e
                        WHERE e.demo=0 AND (e.id IN (SELECT other_id FROM journey_links WHERE event_id=?)
                        OR e.id IN (SELECT event_id FROM unit_sightings WHERE primary_id=?))
                        ORDER BY e.created_at LIMIT 12""",(key,key))]
                    if views:
                        info["views"] = views
                    current = db.execute("""SELECT e.evidence,j.priority,j.stage,j.closed_reason
                        FROM events e JOIN journeys j ON e.id=j.event_id WHERE e.id=?""",(key,)).fetchone()
                    if current:
                        info.update(dict(current))
            else:
                raise HTTPException(404, "Invalid event link.")
            if not source.is_file() or source.is_symlink():
                raise HTTPException(410, "Clip no longer available.")
            if not clip:
                return {**info, "remaining":max(1, int(owner["expires"] - time.time()))}
            audit(db, owner["username"], "Accessed clip on phone viewer", key)
        return FileResponse(source, media_type="video/mp4")

    return viewer
