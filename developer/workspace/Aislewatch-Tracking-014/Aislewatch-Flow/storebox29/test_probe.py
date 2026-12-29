"""Regression checks create no footage and never access user stores."""
import sqlite3
import unittest
from . import probe
from .schema import RestoreMismatch,migrate_checked,require_intact


class StorageFaults(unittest.TestCase):
    def test_full_during_migration(self):
        v=probe.migration_full()
        self.assertEqual(v["code"],sqlite3.SQLITE_FULL)
        self.assertEqual(v["partial_objects"],0)
        self.assertEqual(v["retry_enqueued"],1)

    def test_full_after_delete_committed(self):
        v=probe.ack_full()
        self.assertEqual(v["code"],sqlite3.SQLITE_FULL)
        self.assertEqual(v["pending_after_fault"],1)
        self.assertEqual(v["pending_after_reopen"],0)
        self.assertTrue(v["prevented_reuse"] and v["prevented_rollback"])

    def test_interrupted_rollback(self):
        v=probe.interrupted_downgrade()
        self.assertEqual(v["trigger_drops_before_fault"],2)
        self.assertEqual(v["recovered_triggers"],2)
        self.assertTrue(v["retry_downgrade"] and v["reinstall"])

    def test_named_but_stale(self):
        v=probe.stale_restore()
        self.assertEqual(v["intact_pending_at_retry"],1)
        self.assertEqual(v["stale_pending_at_retry"],0)
        self.assertEqual(v["existing_event_rows"],0)
        self.assertEqual(v["guarded_event_rows"],1)

    def test_require_transaction_and_both_triggers(self):
        with probe.fresh() as store:
            with store.open() as con:
                with self.assertRaises(RestoreMismatch):
                    migrate_checked(con)
            for name in ("cleanup19_enqueue","cleanup19_no_reuse"):
                with self.assertRaises(RestoreMismatch):
                    with store.open(True) as con:
                        con.execute("DROP TRIGGER "+name)
                        migrate_checked(con)
                with store.open(True) as con:
                    require_intact(con)


if __name__=="__main__":
    unittest.main()
