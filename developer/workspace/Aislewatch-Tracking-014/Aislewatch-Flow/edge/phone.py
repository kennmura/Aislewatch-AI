"""Opt-in Pushover notification outbox for the single-store edge process."""
import hashlib
import ipaddress
import os
import re
import sqlite3
import threading
import time
from urllib.parse import urlsplit

import httpx

from .db import stamp
from . import journey

API = "https://api.pushover.net/1/messages.json"
TTL = 120


def owner_origin(value):
    """Accept an HTTPS origin only. Never use the incoming request Host header."""
    if not value:
        return ""
    if not re.fullmatch(r"https://[A-Za-z0-9.\[\]:-]+/?", value):
        return None
    try:
        parts = urlsplit(value)
        if not parts.hostname or parts.port == 0 or parts.netloc.endswith(":"):
            return None
        if parts.hostname == "localhost" or parts.hostname.endswith(".localhost"):
            return None
        try:
            addr = ipaddress.ip_address(parts.hostname)
            addr = getattr(addr, "ipv4_mapped", None) or addr
            if addr.is_loopback or addr.is_unspecified:
                return None
        except ValueError:
            if re.fullmatch(r"(?:0x[0-9a-f]+|[0-9]+)", parts.hostname.split(".")[-1]):
                return None
        if ":" not in parts.hostname:
            if len(parts.hostname) > 253 or not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in parts.hostname.split(".")
            ):
                return None
        host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        port = f":{parts.port}" if parts.port else ""
        if (host + port) != parts.netloc.lower():
            return None
        return "https://" + host + (port if parts.port != 443 else "")
    except ValueError:
        return None


class Phone:
    def __init__(self, storage, *, transport=None):
        self.storage = storage
        self.transport = transport
        self.signal = threading.Event()
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.worker = None
        self.enabled = os.environ.get("AISLEWATCH_PHONE_ENABLED") == "1"
        self.fields = {"token": os.getenv("AISLEWATCH_PUSHOVER_TOKEN", ""),
                       "user": os.getenv("AISLEWATCH_PUSHOVER_USER", "")}
        device = os.getenv("AISLEWATCH_PUSHOVER_DEVICE", "")
        origin = owner_origin(os.getenv("AISLEWATCH_OWNER_URL", ""))
        self.origin = origin or ""
        self.configured = bool(self.enabled and origin is not None
                               and all(re.fullmatch("[A-Za-z0-9]{30}", v) for v in self.fields.values())
                               and re.fullmatch("[A-Za-z0-9_-]{0,25}", device))
        if device:
            self.fields["device"] = device
        # A routing change must never forward a previous owner's backlog.
        route = "|".join([*self.fields.values(), self.origin]).encode()
        self.route = hashlib.sha256(route).hexdigest() if self.configured else ""

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        self.done.clear()
        with self.storage.open(True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS phone_queue(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL
                REFERENCES events(id) ON DELETE CASCADE, queued REAL NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0)""")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='journeys'").fetchone():
                journey.migrate(db)
            if "priority" not in {c[1] for c in db.execute("PRAGMA table_info(phone_queue)")}:
                db.execute("ALTER TABLE phone_queue ADD COLUMN priority TEXT NOT NULL DEFAULT 'normal'")
            db.execute("""CREATE TABLE IF NOT EXISTS phone_escalations(
                event_id TEXT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
                generation INTEGER NOT NULL)""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS phone_reviewed AFTER UPDATE OF status ON events
                WHEN NEW.status != 'pending'
                BEGIN DELETE FROM phone_queue WHERE event_id=NEW.id; END""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS phone_superseded AFTER UPDATE OF priority,stage ON journeys
                WHEN NEW.stage='closed' OR OLD.priority!=NEW.priority
                BEGIN DELETE FROM phone_queue WHERE event_id=NEW.event_id; END""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS phone_secondary AFTER INSERT ON journey_links
                BEGIN DELETE FROM phone_queue WHERE event_id=NEW.other_id; END""")
            db.execute("""CREATE TABLE IF NOT EXISTS phone_state(
                id INTEGER PRIMARY KEY CHECK(id=1), route TEXT NOT NULL, latest TEXT, updated_at TEXT,
                next_send REAL NOT NULL DEFAULT 0, next_test REAL NOT NULL DEFAULT 0)""")
            row = db.execute("SELECT route FROM phone_state").fetchone()
            if not row or row[0] != self.route or not self.configured:
                db.execute("DELETE FROM phone_queue")
                db.execute("INSERT OR REPLACE INTO phone_state(id,route) VALUES(1,?)", (self.route,))
        if self.configured:
            self.worker = threading.Thread(target=self._run, daemon=True, name="phone-outbox")
            self.worker.start()

    def stop(self):
        self.done.set()
        self.signal.set()
        if self.worker:
            self.worker.join()

    def queue(self, db, event_id, kind, live, priority="normal"):
        """Call in the same write transaction as the event or escalation."""
        if kind=="pilot_review" or not self.configured or not live or priority not in ("normal","immediate","high"):
            return
        row = db.execute("""SELECT j.priority FROM events e LEFT JOIN journeys j ON e.id=j.event_id
                WHERE e.id=? AND e.kind=? AND e.status='pending' AND e.demo=0
                AND (j.event_id IS NULL OR (j.live=1 AND j.stage<>'closed'))
                AND NOT EXISTS(SELECT 1 FROM journey_links WHERE other_id=e.id)""",
                (event_id, kind)).fetchone()
        if not row or (row["priority"] or "normal") != priority:
            return
        if priority == "normal":
            db.execute("INSERT OR IGNORE INTO phone_queue(event_id,queued) VALUES(?,?)",
                       (event_id,time.time()))
            return
        # A link, binding or repeated enqueue does not create another escalation.
        generation = db.execute("""SELECT COALESCE(MAX(revision)+1,0) FROM journey_steps
                                  WHERE event_id=? AND priority<>?""", (event_id,priority)).fetchone()[0]
        cur = db.execute("""INSERT INTO phone_escalations VALUES(?,?)
                    ON CONFLICT(event_id) DO UPDATE SET generation=excluded.generation
                    WHERE generation<excluded.generation""", (event_id,generation))
        if cur.rowcount:
            # Allocate a new sequence so completion of an earlier in-flight
            # request can never remove a newer alert for the same clip.
            db.execute("DELETE FROM phone_queue WHERE event_id=?", (event_id,))
            db.execute("INSERT INTO phone_queue(event_id,queued,priority) VALUES(?,?,?)",
                       (event_id,time.time(),priority))

    def wake(self):
        if self.configured:
            self.signal.set()

    def status(self):
        with self.storage.open() as db:
            row = db.execute("""SELECT latest,updated_at,next_send,(SELECT count(*) FROM phone_queue) pending
                                FROM phone_state WHERE id=1""").fetchone()
        state = "ready" if self.configured else ("invalid" if self.enabled else "disabled")
        if row["latest"] in ("rejected", "quota") and row["next_send"] > time.time():
            state = "blocked"
        return dict(configured=self.configured, linked=bool(self.configured and self.origin),
                    state=state, latest=row["latest"], pending=row["pending"], updated_at=row["updated_at"])

    def _post(self, event_id=None, priority="normal"):
        fields = dict(self.fields, title="Aislewatch", ttl=str(TTL))
        if event_id is None:
            fields["message"] = "TEST • Phone notifications check. No incident."
        elif priority == "high":
            fields["message"] = "High priority. Please review this activity now."
        elif priority == "immediate":
            fields["message"] = "Immediate review requested. Open the activity clip."
        else:
            fields["message"] = "New activity for human review. Open your review inbox."
        if self.origin:
            if event_id is not None and not re.fullmatch(r"[a-f0-9]{32}", event_id):
                return "invalid_event"
            fields.update(url=f"{self.origin}/#event={event_id or 'test'}", url_title="Review clip securely")
        try:
            with httpx.Client(transport=self.transport, timeout=4, trust_env=False,
                              follow_redirects=False) as client:
                response = client.post(API, data=fields)
            if response.status_code == 429:
                return "quota"
            if 400 <= response.status_code < 500:
                return "rejected"
            if response.status_code == 200:
                body = response.json()
                if isinstance(body, dict) and type(body.get("status")) is int:
                    return "accepted" if body["status"] == 1 else "rejected"
        except (httpx.HTTPError, OSError, ValueError):
            pass  # No raw responses, request bodies or exception details leave this boundary.
        return "unavailable"

    def test(self):
        """Owner-only route. Never synthesize a real event, never retry a test."""
        if not self.configured or self.done.is_set():
            return dict(accepted=False, outcome="disabled")
        if not self.lock.acquire(timeout=.2):
            return dict(accepted=False, outcome="busy")
        try:
            with self.storage.open(True) as db:
                row = db.execute("SELECT * FROM phone_state").fetchone()
                now = time.time()
                if row["latest"] in ("quota", "rejected") and row["next_send"] > now:
                    return dict(accepted=False, outcome=row["latest"])
                if max(row["next_test"], row["next_send"]) > now:
                    return dict(accepted=False, outcome="throttled")
                db.execute("UPDATE phone_state SET next_test=?", (now+15,))
            outcome = self._post()
            with self.storage.open(True) as db:
                delay = self._delay(outcome, 1) if outcome != "accepted" else 0
                db.execute("UPDATE phone_state SET latest=?,updated_at=?,next_send=?",
                           (outcome, stamp(), time.time()+delay))
            return dict(accepted=outcome == "accepted", outcome=outcome)
        finally:
            self.lock.release()

    def _delay(self, outcome, attempt):
        if outcome == "unavailable":
            return min(60, 5 * 2**(attempt-1))
        if outcome in ("quota", "rejected"):
            return 3600
        return 2 if self.origin else 15

    def _dispatch(self):
        with self.storage.open(True) as db:
            now = time.time()
            db.execute("""DELETE FROM phone_queue WHERE queued<=? OR attempts>=3 OR NOT EXISTS
                (SELECT 1 FROM events e LEFT JOIN journeys j ON j.event_id=e.id
                 WHERE e.id=phone_queue.event_id AND e.status='pending' AND e.demo=0
                 AND e.created_at>=? AND COALESCE(j.priority,'normal')=phone_queue.priority
                 AND (j.event_id IS NULL OR (j.stage!='closed' AND j.live=1))
                 AND NOT EXISTS(SELECT 1 FROM journey_links WHERE other_id=e.id))""",
                 (now-TTL, journey.retention_cutoff(db)))
            first = db.execute("""SELECT * FROM phone_queue ORDER BY
                CASE priority WHEN 'high' THEN 0 WHEN 'immediate' THEN 1 ELSE 2 END,seq LIMIT 1""").fetchone()
            if first is None:
                return 30
            state = db.execute("SELECT next_send,latest FROM phone_state").fetchone()
            wait = state["next_send"] - now
            urgent = first["priority"] != "normal"
            # Urgent work overtakes routine spacing, never provider backoff,
            # quotas or device quiet hours. No provider priority override.
            if wait > 0 and not (urgent and state["latest"] == "accepted"):
                return min(wait, 30)
            batch = not self.origin and not urgent
            if batch:
                end = db.execute("SELECT max(seq) FROM phone_queue WHERE priority='normal'").fetchone()[0]
                scope = "priority='normal' AND seq<=?"
            else:
                end = first["seq"]
                scope = "seq=?"
            attempt = first["attempts"]+1
            db.execute("UPDATE phone_queue SET attempts=attempts+1 WHERE " + scope, (end,))
            db.execute("UPDATE phone_state SET next_send=?", (now+5,))
        outcome = self._post(first["event_id"], first["priority"])
        delay = self._delay(outcome, attempt)
        with self.storage.open(True) as db:
            if outcome == "unavailable" and attempt < 3:
                latest = "retrying"
            else:
                latest = "failed" if outcome == "unavailable" else outcome
                db.execute("DELETE FROM phone_queue WHERE " + scope, (end,))
            db.execute("UPDATE phone_state SET latest=?,updated_at=?,next_send=?",
                       (latest, stamp(), time.time()+delay))
            if outcome == "accepted" and db.execute(
                    "SELECT 1 FROM phone_queue WHERE priority<>'normal' LIMIT 1").fetchone():
                return 0
        return delay

    def _run(self):
        while not self.done.is_set():
            self.signal.clear()
            try:
                with self.lock:
                    if self.done.is_set():
                        return
                    wait = self._dispatch()
            except sqlite3.Error:
                wait = 5
            self.signal.wait(wait)
