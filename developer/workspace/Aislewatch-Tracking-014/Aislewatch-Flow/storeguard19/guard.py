"""Optional local storage subclass for isolated rehearsals. Never patches the store."""
from contextvars import ContextVar
import os
import re
import stat

from edge.db import Storage, audit, stamp
from edge.journey import prune

_EVENT = re.compile(r"[0-9a-f]{32}")
_DEFER = ContextVar("storeguard19_defer", default=None)


class PendingCleanup(OSError):
    """Only counts are public. No clip names, event IDs or paths in logs."""

    def __init__(self, n):
        self.count = n
        super().__init__(f"Media cleanup pending for {n} events")


def migrate(con):
    # The same commit removes the event and persists the media deletion request.
    con.execute("""CREATE TABLE IF NOT EXISTS cleanup19(
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE
            CHECK(length(event_id)=32 AND event_id NOT GLOB '*[^0-9a-f]*')
        )""")
    con.execute("""CREATE TRIGGER IF NOT EXISTS cleanup19_enqueue
        AFTER DELETE ON events WHEN OLD.demo = 0
        BEGIN INSERT INTO cleanup19(event_id) VALUES (OLD.id); END""")
    con.execute("""CREATE TRIGGER IF NOT EXISTS cleanup19_no_reuse
        BEFORE INSERT ON events WHEN EXISTS(SELECT 1 FROM cleanup19 WHERE event_id=NEW.id)
        BEGIN SELECT RAISE(ABORT,'Event cleanup pending'); END""")


def rollback(con):
    """With writers stopped, only after all outstanding deletions have completed."""
    n = con.execute("SELECT count(*) FROM cleanup19").fetchone()[0]
    if n:
        raise PendingCleanup(n)
    con.execute("DROP TRIGGER cleanup19_no_reuse")
    con.execute("DROP TRIGGER cleanup19_enqueue")
    con.execute("DROP TABLE cleanup19")


def directory(path):
    s = path.lstat()
    if not stat.S_ISDIR(s.st_mode) or getattr(s, "st_file_attributes", 0) & 1024 or path.resolve() != path:
        raise OSError("Unsafe media directory")
    return s


class GuardedStorage(Storage):
    def initialize(self):
        super().initialize()
        self._media = directory(self.media)
        with self.open(True) as con:
            migrate(con)

    def pending(self):
        with self.open() as con:
            return con.execute("SELECT count(*) FROM cleanup19").fetchone()[0]

    def _regular(self, path):
        if path.parent != self.media or not os.path.samestat(self._media, directory(self.media)):
            raise OSError("Changed media directory")
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, "st_file_attributes", 0) & 1024):
            raise OSError("Indirect media file")
        return True

    def _unlink(self, path):
        if self._regular(path):
            path.unlink(missing_ok=True)

    def _finish(self, key, seq=None):
        if type(key) is not str or not _EVENT.fullmatch(key):
            raise ValueError("Invalid event ID")
        with self.open(True) as con:
            # A worker holds this same store write lock across media moves and insert.
            if seq is not None and not con.execute(
                    "SELECT 1 FROM cleanup19 WHERE seq=? AND event_id=?", (seq,key)).fetchone():
                return True
            if con.execute("SELECT 1 FROM events WHERE id=?", (key,)).fetchone():
                raise RuntimeError("Refusing to remove active media")
            failed = False
            for ext in (".jpg", ".mp4"):
                try:
                    self._unlink(self.media/(key+ext))
                except OSError:
                    failed = True
            if failed:
                # Failed initial publication can leave files without a committed row.
                con.execute("INSERT OR IGNORE INTO cleanup19(event_id) VALUES(?)", (key,))
            else:
                con.execute("DELETE FROM cleanup19 WHERE event_id=?", (key,))
        return not failed

    def remove_files(self, event_id):
        if _DEFER.get() is self:
            return  # The committed trigger already enqueued every non-demo event.
        if not self._finish(event_id):
            raise PendingCleanup(1)

    def retry(self):
        # A single finite pass, with no directory sweeps or retry spin on locked files.
        cursor = 0
        with self.open() as con:
            end = con.execute("SELECT COALESCE(max(seq),0) FROM cleanup19").fetchone()[0]
        while cursor < end:
            with self.open() as con:
                rows = con.execute("""SELECT seq,event_id FROM cleanup19 WHERE seq>? AND seq<=?
                    ORDER BY seq LIMIT 64""", (cursor,end)).fetchall()
            if not rows:
                break
            for seq, key in rows:
                self._finish(key, seq)
                cursor = seq
        remaining = self.pending()
        if remaining:
            raise PendingCleanup(remaining)

    def purge(self):
        with self.open() as con:
            if not con.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='cleanup19_enqueue'").fetchone():
                raise RuntimeError("Retry migration required")
        token = _DEFER.set(self)
        try:
            super().purge()
        finally:
            _DEFER.reset(token)
        self.retry()

    def quarantine_restore(self, deleted):
        """Offline copy only. Reapply separately reconciled post-snapshot event deletions.

        No authentication of deletion receipts here. Never reconnect a restored copy
        based on this result. Credentials and user-account changes need separate review.
        """
        if type(deleted) not in (list, tuple) or not all(
                type(key) is str and _EVENT.fullmatch(key) for key in deleted):
            raise ValueError("Explicit reconciled deletion inventory required")
        with self.exclusive():
            with self.open(True) as con:
                if (con.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or
                        con.execute("PRAGMA foreign_key_check").fetchone()):
                    raise RuntimeError("Invalid restored database")
                con.execute("DELETE FROM sessions")
                con.execute("UPDATE cameras SET enabled=0,status='stopped',updated_at=?", (stamp(),))
                if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='phone_queue'").fetchone():
                    con.execute("DELETE FROM phone_queue")
                con.execute("UPDATE settings SET model=NULL")
                con.execute("UPDATE events SET priority=NULL")
                con.executemany("DELETE FROM events WHERE id=?", [(key,) for key in deleted])
                prune(con)
                audit(con, "System", "Offline restore quarantine")
            self.purge()
            with self.open() as con:
                expected = set()
                for row in con.execute("SELECT id FROM events WHERE demo=0"):
                    if not _EVENT.fullmatch(row[0]):
                        raise RuntimeError("Invalid restored event ID")
                    for ext in (".jpg", ".mp4"):
                        expected.add(row[0]+ext)
                if (expected != {p.name for p in self.media.iterdir()} or
                        any(not self._regular(self.media/name) for name in expected)):
                    raise RuntimeError("Missing or unexpected restored media")
        return "QUARANTINED"
