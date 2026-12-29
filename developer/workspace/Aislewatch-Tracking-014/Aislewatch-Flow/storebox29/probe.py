"""SQLite regression probes. Only self-created disposable app databases."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import platform
import sqlite3
import sys
import time

from edge.db import Storage
from storeguard19.guard import GuardedStorage, PendingCleanup, migrate, rollback
from .schema import RestoreMismatch,migrate_checked,require_intact,signature

HERE=Path(__file__).resolve().parent
RECEIPT=HERE/"receipt.json"
KEY="a"*32


def check(ok):
    if not ok:
        raise AssertionError("Offline storage invariant failed")


@contextmanager
def fault(error, code=None):
    try:
        yield
    except error as exc:
        if code is not None:
            check(exc.sqlite_errorcode==code)
    else:
        raise AssertionError("Expected fault did not occur")


def cap(con):
    count=con.execute("PRAGMA page_count").fetchone()[0]
    check(count<128 and con.execute("PRAGMA page_size").fetchone()[0]<=8192)
    check(con.execute(f"PRAGMA max_page_count={count}").fetchone()[0]==count)
    return count


class QuotaStorage(GuardedStorage):
    """Constrain only the sandbox's next writer connection, never its volume."""
    quota=False

    @contextmanager
    def open(self,write=False):
        with super().open(write) as con:
            if self.quota and write:
                cap(con)
            yield con


@contextmanager
def fresh(cls=GuardedStorage):
    with TemporaryDirectory(prefix="test_",dir=HERE) as raw:
        home=Path(raw).resolve()
        check(home.parent==HERE and not any(home.iterdir()))
        store=cls(home)
        store.initialize()
        with store.open() as con:
            check(con.execute("PRAGMA journal_mode").fetchone()[0]=="wal")
        yield store
        with store.open() as con:
            check(con.execute("PRAGMA integrity_check").fetchone()[0]=="ok")
            check(not con.execute("PRAGMA foreign_key_check").fetchall())
        check(not any(store.media.iterdir()) and not any(store.work.iterdir()))
        check(sum(x.stat().st_size for x in home.iterdir() if x.is_file())<2**20)


def add_metadata(con):
    # One synthetic metadata row with no media, sessions or camera configuration.
    con.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,offset)
                VALUES(?, 'offline','fixture','test','test','2000-01-01T00:00:00.000Z',0,0)""",(KEY,))


def counts(store):
    with store.open() as con:
        return [con.execute("SELECT count(*) FROM "+name).fetchone()[0] for name in ("events","cleanup19")]


def migration_full():
    with fresh(Storage) as store:
        with fault(sqlite3.OperationalError,sqlite3.SQLITE_FULL):
            with store.open(True) as con:
                pages=cap(con)
                migrate(con)
        with store.open() as con:
            check(signature(con)==())
        # New connection and regular page quota for the retry.
        with store.open(True) as con:
            migrate_checked(con)
            migrate_checked(con)
            add_metadata(con)
            con.execute("DELETE FROM events")
        check(counts(store)==[0,1])
        return dict(code=sqlite3.SQLITE_FULL,page_limit=pages,partial_objects=0,retry_enqueued=1)


def ack_full():
    with fresh(QuotaStorage) as store:
        with store.open(True) as con:
            add_metadata(con)
            con.execute("DELETE FROM events")
            # Allocate only when acknowledging a completed deletion request.
            # The files are already absent. This is an idempotent retry path.
            con.execute("""CREATE TRIGGER test_ack AFTER DELETE ON cleanup19
                           BEGIN UPDATE settings SET model=zeroblob(262144); END""")
        before=counts(store)
        check(before==[0,1])
        store.quota=True
        try:
            with fault(sqlite3.OperationalError,sqlite3.SQLITE_FULL):
                store.retry()
        finally:
            store.quota=False
        check(counts(store)==before)
        with store.open() as con:
            check(con.execute("SELECT model FROM settings").fetchone()[0] is None)
        with fault(PendingCleanup):
            with store.open(True) as con:
                rollback(con)
        with store.open(True) as con:
            con.execute("DROP TRIGGER test_ack")
        with fault(sqlite3.IntegrityError):
            with store.open(True) as con:
                add_metadata(con)
        # Fresh object reopens the same disposable database and drains the queue.
        restarted=GuardedStorage(store.home)
        restarted.initialize()
        restarted.retry()
        restarted.retry()
        check(counts(restarted)==[0,0])
        return dict(code=sqlite3.SQLITE_FULL,ack_allocation_bytes=262144,pending_after_fault=1,
                    prevented_reuse=True,prevented_rollback=True,pending_after_reopen=0)


def interrupted_downgrade():
    with fresh() as store:
        drops=[]
        def deny_table(kind,arg,*rest):
            if kind==sqlite3.SQLITE_DROP_TRIGGER:
                drops.append(arg)
            if kind==sqlite3.SQLITE_DROP_TABLE and arg=="cleanup19":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        with fault(sqlite3.DatabaseError,sqlite3.SQLITE_AUTH):
            with store.open(True) as con:
                con.set_authorizer(deny_table)
                rollback(con)
        check(drops==["cleanup19_no_reuse","cleanup19_enqueue"])
        with store.open(True) as con:
            require_intact(con)
            add_metadata(con)
            con.execute("DELETE FROM events")
        check(counts(store)==[0,1])
        store.retry()
        with store.open(True) as con:
            rollback(con)
        with store.open(True) as con:
            check(not signature(con))
            migrate_checked(con)
        return dict(code=sqlite3.SQLITE_AUTH,trigger_drops_before_fault=len(drops),
                    recovered_triggers=2,retry_downgrade=True,reinstall=True)


def stale_restore():
    # A valid SQLite file can still have stale trigger semantics. This controlled
    # restore mismatch is never applied to a real store or any other working copy.
    class Inspect(GuardedStorage):
        before_retry=None
        def retry(self):
            self.before_retry=self.pending()
            return super().retry()
    outcomes=[]
    for mode in ("intact","existing","checked"):
        with fresh(Inspect) as store:
            with store.open(True) as con:
                add_metadata(con)
                if mode!="intact":
                    con.execute("DROP TRIGGER cleanup19_enqueue")
                    con.execute("""CREATE TRIGGER cleanup19_enqueue AFTER DELETE ON events
                                   WHEN OLD.demo=0 BEGIN SELECT 1; END""")
            store.initialize()
            check(counts(store)==[1,0])
            if mode=="checked":
                with fault(RestoreMismatch):
                    with store.open(True) as con:
                        migrate_checked(con)
                        con.execute("DELETE FROM events")
            else:
                store.purge()
            outcomes.append([*counts(store),store.before_retry])
    check(outcomes==[[0,0,1],[0,0,0],[1,0,None]])
    return dict(intact_pending_at_retry=outcomes[0][2],stale_pending_at_retry=outcomes[1][2],
                existing_event_rows=outcomes[1][0],guarded_event_rows=outcomes[2][0],
                mismatch_quarantined=True)


def run():
    return {f.__name__:f() for f in (migration_full,ack_full,interrupted_downgrade,stale_restore)}


def source():
    paths=[*sorted(HERE.glob("*.py")),HERE.parent/"edge/db.py",HERE.parent/"storeguard19/guard.py"]
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in paths}


def main(mode):
    if mode not in ("write","verify"):
        raise ValueError("Expected write or verify")
    t=time.perf_counter()
    data=dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,source=source(),
              outcomes=run(),offline=True,media_created=0,qualified=False)
    elapsed=round(time.perf_counter()-t,4)
    if mode=="write":
        temp=RECEIPT.with_suffix(".pending")
        check(not RECEIPT.exists())
        with temp.open("x",encoding="utf8") as f:
            json.dump(dict(data,seconds=elapsed),f,sort_keys=True,indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temp.rename(RECEIPT)
    old=json.loads(RECEIPT.read_bytes())
    check(old.pop("seconds")>=0 and old==data)
    print(data["outcomes"],"seconds",elapsed)


if __name__=="__main__":
    main(sys.argv[1])
