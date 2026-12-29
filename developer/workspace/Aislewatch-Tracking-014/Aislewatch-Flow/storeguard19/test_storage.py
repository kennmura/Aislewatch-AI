"""Only generated temporary storage, no real streams, user settings or delivery services."""
from contextlib import ExitStack
from pathlib import Path
import os
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from edge import db, workers
from .before import add, baseline, locked, prepare
from .guard import GuardedStorage, PendingCleanup, migrate, rollback


class StorageRecovery(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = prepare(GuardedStorage(self.root/"active"))

    def count(self, table, store=None):
        with (store or self.store).open() as con:
            return con.execute("SELECT count(*) FROM "+table).fetchone()[0]

    def test_historical_reproduction(self):
        self.assertEqual(baseline(), dict(expired_rows=0, expired_clip_remains=True, active_clip_kept=True))
        if os.name == "nt":
            self.assertEqual(baseline(native=True), dict(expired_rows=0, expired_clip_remains=True, active_clip_kept=True))

    def test_native_reader_lock_release(self):
        path = add(self.store, 33)
        with path.open("rb") as reader:
            if os.name == "nt":
                with self.assertRaises(PendingCleanup):
                    self.store.purge()
                self.assertEqual(self.store.pending(), 1)
                self.assertTrue(path.exists())
            else:
                self.store.purge()
                self.assertFalse(path.exists())
            self.assertTrue(reader.read().startswith(b"generated marker"))
            self.assertEqual(self.count("events"), 0)
        self.store.purge()
        self.assertEqual(self.store.pending(), 0)
        self.assertFalse(path.exists())

    def test_maintenance_retry_without_restart(self):
        first, second = add(self.store, 1), add(self.store, 2)
        kept = add(self.store, 3, False)
        other = self.store.media/("a"*32+".mp4")
        other.write_bytes(b"unrelated marker")
        with locked(first):
            for _ in range(2):
                with self.assertRaises(PendingCleanup) as exc:
                    self.store.purge()
                self.assertEqual(exc.exception.count, 1)
                self.assertNotIn(first.stem, str(exc.exception))
                self.assertTrue(first.exists())
                self.assertFalse(first.with_suffix(".jpg").exists())
                self.assertFalse(second.exists())
                self.assertEqual(self.count("events"), 1)
                self.assertEqual(self.count("journeys"), 1)
                self.assertEqual(self.store.pending(), 1)
        self.store.purge()
        self.assertEqual(self.store.pending(), 0)
        self.assertFalse(first.exists())
        self.assertTrue(kept.exists())
        self.assertTrue(kept.with_suffix(".jpg").exists())
        self.assertTrue(other.exists())
        self.assertEqual(self.count("audit"), 1)

    def test_owner_deletion_and_quarantine(self):
        path = add(self.store, 12, False)
        with self.store.open(True) as con:
            con.execute("DELETE FROM events WHERE id=?", (path.stem,))
        with locked(path.with_suffix(".jpg")):
            with self.assertRaises(PendingCleanup):
                self.store.remove_files(path.stem)
            self.assertFalse(path.exists())
            self.assertTrue(path.with_suffix(".jpg").exists())
            with self.assertRaises(sqlite3.IntegrityError):
                add(self.store, 12, False)
            with self.assertRaises(PendingCleanup):
                with self.store.open(True) as con:
                    rollback(con)
        self.store.purge()
        self.assertFalse(path.with_suffix(".jpg").exists())

    def test_idempotent_migration_and_downgrade(self):
        active = add(self.store, 1, False)
        with self.store.open(True) as con:
            migrate(con)
            migrate(con)
            rollback(con)
        with self.assertRaisesRegex(RuntimeError, "migration"):
            self.store.purge()
        original = prepare(db.Storage(self.store.home))
        original.purge()
        self.assertTrue(active.exists())
        with original.open() as con:
            self.assertFalse(con.execute("SELECT name FROM sqlite_master WHERE name LIKE 'cleanup19%'").fetchall())
            self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertFalse(con.execute("PRAGMA foreign_key_check").fetchall())
        self.assertEqual(prepare(GuardedStorage(original.home)).pending(), 0)

    def test_database_full_rolls_back_delete_and_request(self):
        # SQLite's own page quota causes a real SQLITE_FULL on this one sandbox connection.
        path = add(self.store, 9)
        with self.assertRaises(sqlite3.OperationalError) as exc:
            with self.store.open(True) as con:
                pages = con.execute("PRAGMA page_count").fetchone()[0]
                self.assertEqual(con.execute("PRAGMA max_page_count="+str(pages)).fetchone()[0], pages)
                con.execute("DELETE FROM events WHERE id=?", (path.stem,))
                self.assertEqual(con.execute("SELECT count(*) FROM cleanup19").fetchone()[0], 1)
                con.execute("UPDATE settings SET model=zeroblob(524288)")
        self.assertEqual(exc.exception.sqlite_errorcode, sqlite3.SQLITE_FULL)
        self.assertEqual(self.count("events"), 1)
        self.assertEqual(self.count("journeys"), 1)
        self.assertEqual(self.store.pending(), 0)
        self.assertTrue(path.is_file())
        self.store.purge()
        self.assertEqual(self.count("events"), 0)
        self.assertFalse(path.exists())

    def test_backup_after_commit_before_unlink(self):
        old, active = add(self.store, 3), add(self.store, 4, False)
        with self.store.open(True) as con:
            con.execute("DELETE FROM events WHERE id=?", (old.stem,))
        self.assertTrue(old.exists())
        self.assertEqual(self.store.pending(), 1)
        # Quiescent SQLite snapshot. No executing worker or additional writer.
        target = self.root/"restored"
        target.mkdir()
        with self.store.exclusive():
            with self.store.open() as src:
                dest = sqlite3.connect(target/"edge.sqlite3")
                try:
                    src.backup(dest)
                finally:
                    dest.close()
            shutil.copytree(self.store.media, target/"events")
            with self.assertRaisesRegex(RuntimeError, "camera.key missing"):
                GuardedStorage(target).initialize()
            self.assertFalse((target/"camera.key").exists())
            shutil.copyfile(self.store.home/"camera.key", target/"camera.key")
        restored = prepare(GuardedStorage(target))
        self.assertEqual(restored.pending(), 1)
        # No application startup or orphan sweep. Only the committed request can remove it.
        restored.purge()
        self.assertFalse((restored.media/old.name).exists())
        self.assertFalse((restored.media/old.with_suffix(".jpg").name).exists())
        self.assertEqual(restored.pending(), 0)
        self.assertEqual(self.count("events", restored), 1)
        self.assertEqual(self.count("journeys", restored), 1)
        self.assertEqual(active.read_bytes(), (restored.media/active.name).read_bytes())
        self.assertTrue(old.exists())
        self.assertEqual(self.store.pending(), 1)
        with restored.open() as con:
            self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertFalse(con.execute("PRAGMA foreign_key_check").fetchall())

    def test_block_unsafe_and_active_targets(self):
        item = add(self.store, 4, False)
        for name in ("../example", "x"*32, "a"*31, "", None, "a"*32+".jpg"):
            with self.assertRaises(ValueError):
                self.store.remove_files(name)
        with self.assertRaisesRegex(RuntimeError, "active"):
            self.store.remove_files(item.stem)
        self.assertTrue(item.exists())
        expired = add(self.store, 5)
        # Windows sandbox denied actual hard-link creation. Exercise the metadata
        # branch explicitly and also test a real changed-directory identity below.
        lstat = Path.lstat
        def reported(path):
            info = lstat(path)
            if path == expired:
                return SimpleNamespace(st_nlink=2, st_mode=info.st_mode)
            return info
        with patch.object(Path, "lstat", reported), self.assertRaises(PendingCleanup):
            self.store.purge()
        self.assertEqual(self.store.pending(), 1)
        self.assertTrue(expired.exists())
        original = self.store.media
        self.store.media = self.root/"replacement"
        self.store.media.mkdir()
        substitute = self.store.media/expired.name
        substitute.write_bytes(b"generated substitute marker")
        with self.assertRaises(PendingCleanup):
            self.store.purge()
        self.assertTrue(substitute.exists())
        self.store.media = original
        self.store.purge()
        self.assertFalse(expired.exists())
        self.assertTrue(substitute.exists())

    def test_older_copy_requires_explicit_deletion_reconciliation(self):
        revoked, active = add(self.store, 10, False), add(self.store, 11, False)
        add(self.store, 12)
        with patch.dict(os.environ, {}, clear=True):
            service = workers.Supervisor(self.store)
        self.assertFalse(service.phone.configured)
        service.phone.start()  # installs the actual empty outbox schema with delivery disabled
        self.assertIsNone(service.phone.worker)
        service.phone.stop()
        with self.store.open(True) as con:
            con.execute("INSERT INTO users VALUES('id','example','fixture','reviewer','disabled',?)",(db.stamp(),))
            con.execute("INSERT INTO sessions VALUES('invalid-marker','id',9999999999)")
            con.execute("INSERT INTO phone_queue(event_id,queued) VALUES(?,0)", (active.stem,))
            con.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,live,enabled,status,created_at,updated_at)
                VALUES('disabled','fixture','', '[0,0,1,1]',50,0,1,'processing',?,?)""", (db.stamp(),db.stamp()))
        copy = self.root/"prior"
        with self.store.exclusive():
            shutil.copytree(self.store.home, copy, ignore=shutil.ignore_patterns(".running"))
        with self.store.open(True) as con:
            con.execute("DELETE FROM events WHERE id=?", (revoked.stem,))
        self.store.remove_files(revoked.stem)
        restore = prepare(GuardedStorage(copy))
        self.assertTrue((restore.media/revoked.name).is_file())
        self.assertEqual(self.count("sessions", restore), 1)
        with self.assertRaises(ValueError):
            restore.quarantine_restore(None)
        self.assertEqual(restore.quarantine_restore([revoked.stem]), "QUARANTINED")
        self.assertFalse((restore.media/revoked.name).exists())
        self.assertTrue((restore.media/active.name).is_file())
        self.assertEqual(self.count("events", restore), 1)
        self.assertEqual(self.count("sessions", restore), 0)
        self.assertEqual(self.count("phone_queue", restore), 0)
        with restore.open() as con:
            self.assertEqual(con.execute("SELECT enabled FROM cameras").fetchone()[0], 0)
        self.assertEqual(self.count("sessions"), 1)
        self.assertEqual(self.count("phone_queue"), 1)

    def test_unexpected_restore_contents_stop_review(self):
        extra = self.store.media/"unrelated.marker"
        extra.write_bytes(b"generated marker")
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            self.store.quarantine_restore([])
        self.assertTrue(extra.exists())

    def test_missing_restore_file_stops_review(self):
        add(self.store, 6, False)
        copy = self.root/"incomplete"
        with self.store.exclusive():
            shutil.copytree(self.store.home, copy, ignore=shutil.ignore_patterns(".running", "*.mp4"))
        restored = prepare(GuardedStorage(copy))
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            restored.quarantine_restore([])

    def test_more_than_one_batch_no_starvation(self):
        old = [add(self.store, n) for n in range(66)]
        with locked(old[0]), self.assertRaises(PendingCleanup):
            self.store.purge()
        self.assertEqual(self.store.pending(), 1)
        self.assertEqual(sum(p.exists() for p in old), 1)
        self.assertTrue(old[0].exists())
        self.store.retry()
        self.assertFalse(old[0].exists())

    def worker(self, storage, *, low=False, interrupted=False):
        # Replace only the decoder, disk report and delivery channels. The publish
        # callback, file moves, status and SQLite commits are the real edge worker.
        with patch.dict(os.environ, {}, clear=True):
            supervisor = workers.Supervisor(storage)
        cid = db.uid()
        with storage.open(True) as con:
            stamp = db.stamp()
            con.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,live,enabled,status,created_at,updated_at)
                VALUES(?, 'fixture','', '[0,0,1,1]',50,0,1,'processing',?,?)""", (cid,stamp,stamp))
            camera = dict(con.execute("SELECT * FROM cameras WHERE id=?", (cid,)).fetchone())
        upload = storage.work/("upload-"+cid)
        upload.write_bytes(b"test marker")
        def emit(source, live, zone, sensitivity, folder, stop, preview, publish, status, **kwargs):
            self.assertFalse(live)
            self.assertEqual(source, str(upload))
            clip, poster = folder/"in.mp4", folder/"in.jpg"
            clip.write_bytes(b"temporary clip marker")
            if not interrupted:
                poster.write_bytes(b"temporary poster marker")
            publish(dict(kind="zone_activity", reason="test", clip=clip, poster=poster,
                         features=None, duration=10, offset=3))
        with ExitStack() as stack:
            stack.enter_context(patch.object(workers.vision, "run", side_effect=emit))
            stack.enter_context(patch.object(workers.shutil, "disk_usage",
                                            return_value=SimpleNamespace(free=10 if low else 2**30)))
            alert = stack.enter_context(patch.object(supervisor.alerts,"emit"))
            phone = stack.enter_context(patch.object(supervisor.phone,"wake"))
            queue = stack.enter_context(patch.object(supervisor.phone,"queue"))
            stack.enter_context(patch.object(workers.flow,"message",return_value=None))
            if low or interrupted:
                stack.enter_context(self.assertLogs("aislewatch.workers", level="ERROR"))
            supervisor._run(camera, upload, workers.Job())
            phone.assert_not_called()
            queue.assert_not_called()
            if low or interrupted:
                alert.assert_not_called()
        self.assertFalse(upload.exists())
        self.assertFalse(list(storage.work.iterdir()))
        with storage.open() as con:
            status, enabled = con.execute("SELECT status,enabled FROM cameras WHERE id=?", (cid,)).fetchone()
        self.assertEqual((status, enabled), ("error" if low or interrupted else "complete", 0))

    def test_worker_refusal_interrupted_publish_then_recovery(self):
        for cls, name in ((db.Storage,"unchanged"), (GuardedStorage,"wrapped")):
            with self.subTest(name=name):
                storage = prepare(cls(self.root/name))
                self.worker(storage, low=True)
                self.worker(storage, interrupted=True)
                self.assertEqual(self.count("events", storage), 0)
                self.assertFalse(list(storage.media.iterdir()))
                self.worker(storage)
                self.assertEqual(self.count("events", storage), 1)
                self.assertEqual(self.count("journeys", storage), 1)
                self.assertEqual(sorted(p.suffix for p in storage.media.iterdir()), [".jpg",".mp4"])

    def test_uncommitted_publish_cleanup_failure(self):
        with patch.object(self.store, "_unlink", side_effect=PermissionError("simulation")):
            self.worker(self.store, interrupted=True)
        self.assertEqual(self.count("events"), 0)
        self.assertEqual(self.store.pending(), 1)
        self.assertEqual([p.suffix for p in self.store.media.iterdir()], [".mp4"])
        self.store.purge()
        self.assertEqual(self.store.pending(), 0)
        self.assertFalse(list(self.store.media.iterdir()))
