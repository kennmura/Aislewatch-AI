"""Generated local metadata only. No media, service, cameras or customer input."""
from unittest import TestCase
from unittest.mock import patch

from .check import CheckedRestore, RestoreMismatch
from .fixtures import copies, counts

CASES = ((0, .5, 0), (365, 100, 0), (14, 20, 2))


class Checks(TestCase):
    def test_existing_behavior_at_retry_boundary(self):
        for case, expected in zip(CASES, ((0, 1), (1, 0), (0, 0))):
            with self.subTest(case=case), copies(*case) as (owner, original):
                before = []
                original.retry = lambda: before.append(counts(owner))
                original.purge()
                self.assertEqual(before, [expected])

    def test_admission_before_purge_retry_or_restore(self):
        for case in CASES + ((1.5, 3, 0), ("unknown", .5, 0), (14, 20, -1)):
            with self.subTest(case=case), copies(*case, candidate=CheckedRestore) as (owner, db):
                with patch.object(db, "_unlink", side_effect=AssertionError("unexpected cleanup")):
                    for operation in (db.purge, db.retry, lambda: db.quarantine_restore(["a"*32])):
                        with self.assertRaises(RestoreMismatch):
                            operation()
                        self.assertEqual(counts(owner), (1, 0))

    def test_rollback_configuration_change_and_queue(self):
        with copies(candidate=CheckedRestore) as (owner, db):
            for statement in ("DELETE FROM settings",
                              "UPDATE settings SET retention_days = 0",
                              "UPDATE settings SET retention_days = 91"):
                with self.assertRaises(RestoreMismatch):
                    with db.open(True) as con:
                        con.execute(statement)
                        con.execute("DELETE FROM events")
                self.assertEqual(counts(owner), (1, 0))
            with self.assertRaises(RestoreMismatch):
                with db.open(True) as con:
                    con.execute("UPDATE events SET demo = 2")
            with db.open() as con:
                self.assertEqual(con.execute("SELECT demo FROM events").fetchone()[0], 0)

    def test_valid_boundaries_and_demo_behavior(self):
        for case, at_retry in (((1, .5, 0), (1, 0)), ((90, 100, 0), (0, 1)),
                               ((14, 20, 1), (0, 0))):
            with self.subTest(case=case), copies(*case, candidate=CheckedRestore) as (owner, db):
                seen, retry = [], db.retry
                def observe():
                    seen.append(counts(owner))
                    retry()
                db.retry = observe
                db.purge()
                self.assertEqual(seen, [at_retry])
                self.assertEqual(counts(owner), (at_retry[0], 0))

    def test_pending_deletion_preserved_until_valid_reopen(self):
        with copies(candidate=CheckedRestore) as (owner, db):
            with owner.open(True) as con:
                con.execute("DELETE FROM events")
                con.execute("UPDATE settings SET retention_days = -1")
            with self.assertRaises(RestoreMismatch):
                db.retry()
            self.assertEqual(counts(owner), (0, 1))
            # Only this disposable fixture is corrected. The adapter never auto-repairs.
            with owner.open(True) as con:
                con.execute("UPDATE settings SET retention_days = 14")
            reopened = CheckedRestore(owner.home, db.reference)
            reopened.retry()
            reopened.retry()
            self.assertEqual(counts(owner), (0, 0))
