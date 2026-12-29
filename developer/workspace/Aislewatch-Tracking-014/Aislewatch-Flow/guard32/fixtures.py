"""Two private SQLite fixtures per case. No media is ever created."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from edge.db import stamp
from edge.journey import migrate
from retain29.check import OfflineRestore, catalog
from storeguard19.guard import GuardedStorage

HERE = Path(__file__).resolve().parent


@contextmanager
def copies(days=14, age=.5, demo=0, candidate=OfflineRestore):
    with TemporaryDirectory(prefix="case-", dir=HERE) as folder:
        base = Path(folder).resolve()
        if base.parent != HERE:
            raise RuntimeError("scratch_error")
        ref, owner = (GuardedStorage(base / child) for child in ("ref", "new"))
        for db in (ref, owner):
            db.initialize()
            with db.open(True) as con:
                migrate(con)
        with ref.open() as con:
            expected = catalog(con)
        with owner.open(True) as con:
            con.execute("UPDATE settings SET retention_days=?", (days,))
            con.execute("""INSERT INTO events(id, camera_id, camera_name, kind, reason,
                           created_at, duration, offset, demo) VALUES(
                           ?, 'offline', 'fixture', 'test', 'test', ?, 0, 0, ?)""",
                        ("a"*32, stamp(time.time() - age*86400), demo))
            if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("bad_fixture")
        yield owner, candidate(owner.home, expected)
        if any(any(path.iterdir()) for db in (ref, owner) for path in (db.work, db.media)):
            raise RuntimeError("unexpected_fixture_files")


def counts(owner):
    with owner.open() as con:
        return tuple(con.execute("SELECT count(*) FROM " + name).fetchone()[0]
                     for name in ("events", "cleanup19"))


if __name__ == "__main__":
    for settings in ((0, .5, 0), (365, 100, 0), (14, 20, 2)):
        with copies(*settings) as (owner, checked):
            pending = []
            checked.retry = lambda: pending.append(counts(owner))
            checked.purge()
            print("days/age/demo", settings, "event and queue counts before retry", pending)
