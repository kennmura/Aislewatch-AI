import sqlite3,unittest
from contextlib import ExitStack,contextmanager
from .check import OfflineRestore,catalog,RestoreMismatch
from storebox29.probe import fresh,add_metadata,counts,KEY,cap
from edge.journey import migrate

def stale(s):
    with s.open(True) as c:
        c.execute('DROP TRIGGER cleanup19_enqueue')
        c.execute('CREATE TRIGGER cleanup19_enqueue AFTER DELETE ON events BEGIN SELECT 1; END')

class Checked(unittest.TestCase):
    def setUp(self):
        disposables=ExitStack()
        self.addCleanup(disposables.close)
        ref=disposables.enter_context(fresh())
        self.s=disposables.enter_context(fresh())
        for target in (ref,self.s):
            with target.open(True) as c:migrate(c)
        with ref.open() as c:self.catalog=catalog(c)
        with self.s.open(True) as c:add_metadata(c)
        self.guard=OfflineRestore(self.s.home,self.catalog)
    def test_ordinary_purge_retry(self):
        observed=[]
        parent=self.guard.retry
        def hook():
            observed.append(counts(self.guard))
            parent()
        self.guard.retry=hook
        self.guard.purge()
        self.guard.purge()
        self.assertEqual(observed,[[0,1],[0,0]])
        self.assertEqual(counts(self.s),[0,0])
    def test_stale(self):
        stale(self.s)
        for f in (self.guard.retry,self.guard.purge,lambda:self.guard.quarantine_restore([KEY])):
            with self.assertRaises(RestoreMismatch):f()
        self.assertEqual(counts(self.s),[1,0])
    def test_change_between_read_and_retention(self):
        owner=self.s
        class Interleaved(OfflineRestore):
            once=True
            @contextmanager
            def open(self,write=False):
                with super().open(write) as c:yield c
                if not write and self.once:
                    self.once=False
                    stale(owner)
        guard=Interleaved(owner.home,self.catalog)
        with self.assertRaises(RestoreMismatch):guard.purge()
        self.assertFalse(guard.once)
        self.assertEqual(counts(self.s),[1,0])
    def test_extra_trigger(self):
        with self.s.open(True) as c:
            c.execute('CREATE TRIGGER earlier_compat AFTER DELETE ON events BEGIN SELECT 1; END')
        with self.assertRaises(RestoreMismatch):self.guard.purge()
        self.assertEqual(counts(self.s),[1,0])
    def test_offline_restore(self):
        self.assertEqual(self.guard.quarantine_restore([KEY]),'QUARANTINED')
        self.assertEqual(counts(self.s),[0,0])
    def test_read_only(self):
        with self.assertRaises(sqlite3.OperationalError):
            with self.guard.open() as c:c.execute('DELETE FROM events')
        self.assertEqual(counts(self.s),[1,0])
    def test_rollback(self):
        with self.assertRaises(RestoreMismatch):
            with self.guard.open(True) as c:
                c.execute('DROP TRIGGER cleanup19_enqueue')
                c.execute('DELETE FROM events')
        self.assertEqual(counts(self.s),[1,0])
        self.guard.purge()
        self.assertEqual(counts(self.s),[0,0])
    def test_retry_reuse(self):
        with self.guard.open(True) as c:c.execute('DELETE FROM events')
        with self.assertRaises(sqlite3.IntegrityError):
            with self.guard.open(True) as c:add_metadata(c)
        self.assertEqual(counts(self.s),[0,1])
        self.guard.retry()
        with self.guard.open(True) as c:add_metadata(c)
        self.assertEqual(counts(self.s),[1,0])
    def test_full_queue(self):
        with self.assertRaises(sqlite3.OperationalError) as ctx:
            with self.guard.open(True) as c:
                cap(c)
                for i in range(2048):
                    c.execute('INSERT INTO cleanup19(event_id) VALUES(?)',(format(i,'032x'),))
        self.assertEqual(ctx.exception.sqlite_errorcode,sqlite3.SQLITE_FULL)
        self.assertEqual(counts(self.s),[1,0])
        self.guard.purge()
        self.assertEqual(counts(self.s),[0,0])
    def test_initialization_disabled(self):
        with self.assertRaises(RestoreMismatch):self.guard.initialize()
    def test_missing_journey_schema(self):
        with fresh() as incomplete:
            with incomplete.open() as c:missing=catalog(c)
            with self.assertRaises(RestoreMismatch):OfflineRestore(incomplete.home,missing)
    def test_early_commit(self):
        with self.assertRaises(sqlite3.DatabaseError):
            with self.guard.open(True) as c:
                c.execute('DELETE FROM events')
                c.commit()
        self.assertEqual(counts(self.s),[1,0])
