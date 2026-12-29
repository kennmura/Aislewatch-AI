"""Local, single-store storage. Each transaction gets its own SQLite handle."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import time
from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[1]


def stamp(epoch=None):
    instant = datetime.fromtimestamp(time.time() if epoch is None else epoch, timezone.utc)
    return instant.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def uid():
    return secrets.token_hex(16)


def password_record(password, salt=None):
    salt = secrets.token_bytes(16) if salt is None else salt
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3,
                           dklen=32, maxmem=96 * 1024 * 1024)
    return f"{salt.hex()}:{digest.hex()}"


def matches(candidate, record):
    salt = bytes.fromhex(record.split(":")[0])
    return hmac.compare_digest(password_record(candidate, salt), record)


def audit(db, actor, action, target=""):
    db.execute("INSERT INTO audit(created_at,actor,action,target) VALUES(?,?,?,?)",
               (stamp(), actor, action, target))


class Storage:
    def __init__(self, home):
        self.home = Path(home).expanduser().resolve()
        if self.home.is_relative_to((ROOT / "web").resolve()):
            raise RuntimeError("AISLEWATCH_HOME must be outside the public web directory.")
        self.media = self.home / "events"
        self.work = self.home / "work"
        self.db_path = self.home / "edge.sqlite3"

    @contextmanager
    def exclusive(self):
        """An accidental second server must not purge the first one's active uploads."""
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.home / ".running").open("a+b") as lock:
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("Store is already running or data lock unavailable.") from None
            yield

    def initialize(self):
        for path in (self.home, self.media, self.work):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
        keyfile = self.home / "camera.key"
        if not keyfile.exists():
            if self.db_path.exists():
                raise RuntimeError("camera.key missing. Restore the original key from secure backup.")
            with os.fdopen(os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(Fernet.generate_key())
        self.cipher = Fernet(keyfile.read_bytes())
        with self.open() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                  id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
                  role TEXT NOT NULL CHECK(role IN ('owner', 'reviewer')),
                  password_hash TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                  digest TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                  expires REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                  singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                  store TEXT NOT NULL DEFAULT '', retention_days INTEGER NOT NULL DEFAULT 14,
                  demo INTEGER NOT NULL DEFAULT 0, model TEXT
                );
                INSERT OR IGNORE INTO settings(singleton) VALUES (1);
                CREATE TABLE IF NOT EXISTS cameras (
                  id TEXT PRIMARY KEY, name TEXT NOT NULL, location TEXT NOT NULL,
                  uri BLOB, zone TEXT NOT NULL, sensitivity INTEGER NOT NULL,
                  focus TEXT NOT NULL DEFAULT 'all' CHECK(focus IN ('all','changes')),
                  live INTEGER NOT NULL, demo INTEGER NOT NULL DEFAULT 0,
                  enabled INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                  id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, camera_name TEXT NOT NULL,
                  kind TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,
                  duration REAL NOT NULL, offset REAL NOT NULL, clip_start REAL NOT NULL DEFAULT 0, demo INTEGER NOT NULL DEFAULT 0,
                  status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','flagged','dismissed','uncertain')),
                  notes TEXT NOT NULL DEFAULT '', reviewer TEXT, reviewed_at TEXT, features TEXT,
                  priority REAL, revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS events_date ON events(created_at DESC);
                CREATE TABLE IF NOT EXISTS audit (
                  id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, actor TEXT NOT NULL,
                  action TEXT NOT NULL, target TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS audit_date ON audit(created_at);
            """)

            if "focus" not in {r[1] for r in db.execute("PRAGMA table_info(cameras)")}:
                db.execute("ALTER TABLE cameras ADD COLUMN focus TEXT NOT NULL DEFAULT 'all'")

    @contextmanager
    def open(self, write=False):
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def remove_files(self, event_id):
        for ext in (".jpg", ".mp4"):
            (self.media / (event_id + ext)).unlink(missing_ok=True)

    def purge(self):
        with self.open(True) as db:
            retention = db.execute("SELECT retention_days FROM settings").fetchone()[0]
            limit = stamp(time.time() - retention * 86400)
            expired = db.execute("SELECT id FROM events WHERE created_at < ?", (limit,)).fetchall()
            if expired:
                db.execute("DELETE FROM events WHERE created_at < ?", (limit,))
                db.execute("UPDATE settings SET model=NULL")
                db.execute("UPDATE events SET priority=NULL")
                audit(db, "System", "Retention cleanup", f"{len(expired)} events")
            db.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
            db.execute("DELETE FROM audit WHERE created_at < ?", (stamp(time.time()-90*86400),))
        for row in expired:
            self.remove_files(row["id"])


def seed_demo(db, actor):
    demo = ROOT / "samples"
    if not all((demo / f"shelf-test.{ext}").is_file() for ext in ("jpg","mp4")):
        raise FileNotFoundError("Demo media unavailable")
    names = {1: "Beverage aisle", 2: "Front register", 3: "Snack aisle", 4: "Store entrance"}
    places = ["East wall", "Checkout", "Aisle 3", "Main doors"]
    reasons = {
        "shelf_change": "A change persisted in the shelf zone after movement stopped.",
        "rapid_activity": "Several movements crossed the monitored area in quick succession.",
        "zone_activity": "Sustained movement was detected in the selected zone.",
    }
    now = time.time()
    for n, name in names.items():
        db.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,live,demo,enabled,status,created_at,updated_at)
          VALUES(?,?,?,?,50,0,1,0,'demo',?,?)""",
                   (f"demo{n}", name, places[n-1], "[0.10,0.12,0.80,0.76]", stamp(now-7*86400), stamp(now)))
    for n, minutes, kind, status in (
        (1, 2, "shelf_change", "pending"), (3, 17, "rapid_activity", "pending"),
        (2, 44, "zone_activity", "pending"), (4, 1460, "zone_activity", "dismissed"),
        (3, 1995, "shelf_change", "flagged"), (2, 3280, "rapid_activity", "uncertain"),
        (4, 6110, "zone_activity", "dismissed"), (1, 7844, "rapid_activity", "dismissed"),
    ):
        created = now - minutes*60
        reviewed = status != "pending"
        db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,offset,demo,
            status,reviewer,reviewed_at) VALUES(?,?,?,?,?,?,8,3,1,?,?,?)""",
           (uid(), f"demo{n}", names[n], kind, reasons[kind], stamp(created), status,
            "Sample reviewer" if reviewed else None, stamp(created+120) if reviewed else None))
    db.execute("UPDATE settings SET demo=1")
    audit(db, actor, "Loaded sample events")
