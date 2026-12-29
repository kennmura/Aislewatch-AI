"""Reproduce the orphaned file after simulated sharing contention using generated data."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from edge import db, flow


def prepare(storage):
    storage.initialize()
    with storage.open(True) as con:
        flow.migrate(con)
        con.execute("UPDATE settings SET retention_days=1")
    return storage


def add(storage, n, expired=True):
    key = format(n, "032x")
    stamp = "2000-01-01T00:00:00.000Z" if expired else db.stamp()
    with storage.open(True) as con:
        con.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,offset)
            VALUES(?,?,?,?,?,?,?,?)""", (key,"fixture","fixture","zone_activity","synthetic",stamp,10,3))
        flow.record(con, key, dict(kind="zone_activity"), False, stamp)
        for ext in (".jpg", ".mp4"):
            (storage.media/(key+ext)).write_bytes(b"generated marker "+ext.encode())
    return storage.media/(key+".mp4")


@contextmanager
def locked(target):
    unlink = Path.unlink
    def intercept(path, *args, **kwargs):
        if path == target:
            raise PermissionError("simulated sharing violation")
        return unlink(path, *args, **kwargs)
    with patch.object(Path, "unlink", intercept):
        yield


def baseline(native=False):
    with TemporaryDirectory() as root:
        store = prepare(db.Storage(root))
        expired = add(store, 1)
        kept = add(store, 2, expired=False)
        try:
            with (expired.open("rb") if native else locked(expired)):
                store.purge()
        except PermissionError:
            pass
        else:
            raise AssertionError("expected simulated sharing violation")
        store.purge()
        with store.open() as con:
            old = con.execute("SELECT count(*) FROM events WHERE id=?", (expired.stem,)).fetchone()[0]
        return dict(expired_rows=old, expired_clip_remains=expired.exists(), active_clip_kept=kept.exists())


if __name__ == "__main__":
    print("Historical Storage.purge, after unlock and retry", baseline())
    if os.name == "nt":
        print("Historical Storage.purge, native Windows reader closed and purge retried", baseline(native=True))
    print("Generated file markers. No release evidence.")
