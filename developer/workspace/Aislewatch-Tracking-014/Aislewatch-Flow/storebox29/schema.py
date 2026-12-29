"""Proposed offline schema precondition. No silent repair of a changed restore."""
import sqlite3
from contextlib import closing
from functools import lru_cache
from storeguard19.guard import migrate


class RestoreMismatch(RuntimeError):
    pass


def signature(con):
    return tuple(tuple(r) for r in con.execute(
        """SELECT type,name,tbl_name,sql FROM sqlite_master
           WHERE name LIKE 'cleanup19%' OR tbl_name='cleanup19'
           ORDER BY type,name"""))


@lru_cache(maxsize=1)
def expected():
    # Derive the exact definitions from the incumbent migration, never from
    # the restored store. DDL variations are deliberately quarantined.
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE events(id TEXT PRIMARY KEY, demo INTEGER NOT NULL)")
        migrate(con)
        return signature(con)


def require_intact(con):
    """Caller must own the write transaction through any subsequent mutation."""
    if not con.in_transaction or signature(con)!=expected():
        raise RestoreMismatch("Cleanup schema unverifiable. Keep this copy offline.")


def migrate_checked(con):
    if not con.in_transaction:
        raise RestoreMismatch("Explicit write transaction required.")
    if not signature(con):
        migrate(con)
    require_intact(con)
