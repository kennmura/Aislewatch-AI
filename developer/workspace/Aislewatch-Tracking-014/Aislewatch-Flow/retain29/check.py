from contextlib import contextmanager
import sqlite3
from storeguard19.guard import GuardedStorage,directory
from storebox29.schema import require_intact,RestoreMismatch

def catalog(db):
    return tuple(tuple(x) for x in db.execute(
      "SELECT type,name,tbl_name,sql FROM main.sqlite_schema "
      "WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"))

class OfflineRestore(GuardedStorage):
    """Offline rehearsals only. Requires independently initialized schema. No automatic repairs."""
    def __init__(self,home,reference):
        super().__init__(home)
        required={'journey_lines','journeys','journey_steps','events','sessions','cleanup19','cameras','settings'}
        if not reference or not required.issubset({r[1] for r in reference if r[0]=='table'}):
            raise RestoreMismatch('Incomplete reference')
        self.reference=reference
        self._media=directory(self.media)

    def initialize(self):
        raise RestoreMismatch('Restore checking cannot initialize or migrate a database')

    def _check(self,con):
        require_intact(con)
        if catalog(con)!=self.reference:
            raise RestoreMismatch('Restored database differs from reference')
        if con.execute('SELECT 1 FROM temp.sqlite_schema LIMIT 1').fetchone():
            raise RestoreMismatch('Unexpected temporary schema')
        if con.execute('PRAGMA foreign_keys').fetchone()[0]!=1:
            raise RestoreMismatch('Foreign keys disabled')

    @contextmanager
    def open(self,write=False):
        if type(write) is not bool:raise TypeError('Explicit transaction mode required')
        if (not self.db_path.is_file() or self.db_path.resolve()!=self.db_path or
            self.db_path.stat().st_nlink!=1):
            raise RestoreMismatch('No standalone copy')
        mode='rw' if write else 'ro'
        con=sqlite3.connect(self.db_path.as_uri()+'?mode='+mode,uri=True,timeout=.5)
        con.row_factory=sqlite3.Row
        try:
            con.execute('PRAGMA foreign_keys=ON')
            con.execute('PRAGMA trusted_schema=OFF')
            if not write:con.execute('PRAGMA query_only=ON')
            con.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            self._check(con)
            def keep_transaction(action,first,second,schema,source):
                if action==sqlite3.SQLITE_TRANSACTION and first=='COMMIT':
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            con.set_authorizer(keep_transaction)
            yield con
            self._check(con)
            con.set_authorizer(None)
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
