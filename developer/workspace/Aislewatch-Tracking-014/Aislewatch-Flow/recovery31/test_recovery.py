"""Private generated rollback, frame alignment and session isolation checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from . import trial as t
from .context import Context
from .verify import audit,saved


class Recovery(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old,cls.new=saved()

    def test_complete_set(self):
        self.assertEqual(audit(self.old,self.new),18)
        self.assertEqual(self.old["ordinary"],self.new["ordinary"])

    def test_last_decision(self):
        self.assertEqual(self.old["eof"]["clips"][0]["decoded"],[189,232])
        self.assertEqual(self.old["read"]["clips"],[])
        for mode,result in (("eof","short_eof"),("read","short_read")):
            row=self.new[mode]["clips"][0]
            self.assertEqual((row["decision"],row["status"],row["decoded"]),(231,result,[179,232]))
            self.assertEqual(row["notes"],[[1,"shelf_exit",1,229],[2,"shelf_exit",1,229]])

    def test_full_context_per_observation(self):
        for name,expected in (("mixed_short",39),("mixed_full",41)):
            old=self.old[name]["clips"][1]
            self.assertEqual((old["status"],old["decoded"]),("window_complete",[0,39]))
            new=self.new[name]["clips"][1]
            self.assertEqual([r[-1] for r in new["notes"]],[16,14])
            self.assertEqual(new["decoded"],[0,expected])
            self.assertEqual(new["status"]=="window_complete",expected==41)

    def test_write_and_commit_failure(self):
        self.assertEqual(self.old["commit"]["clips"][0]["decoded"],[0,34])
        self.assertEqual(self.new["commit"]["clips"][0]["decoded"],[0,13])
        self.assertEqual(self.old["encode"],self.new["encode"])
        self.assertEqual(self.new["commit"]["writes"],self.new["ordinary"]["writes"])
        self.assertEqual(self.new["commit"]["files"],4)

    def test_corrupted_readout(self):
        for key,value in (("status","window_complete"),("decoded",[0,41]),("growing",1),
                          ("expected",[0,39]),("notes",[]),("aligned",False)):
            with self.subTest(field=key):
                rows=deepcopy(self.new)
                rows["mixed_short"]["clips"][1][key]=value
                with self.assertRaises(ValueError):
                    audit(self.old,rows)

    def test_cancel_and_session_reuse(self):
        adapter=Context()
        self.assertEqual(t.run("cancel",adapter),self.new["cancel"])
        with self.assertRaises(ValueError):
            t.run("ordinary",adapter)

    def test_cancellation_during_extension_keeps_original(self):
        stop=Event()
        book=t.Book("ordinary")
        self.addCleanup(book.db.close)
        book.generated_source=lambda name,live,cancel:t.samples("ordinary",cancel)
        guard=Context()
        original=t.v._encode
        def encoding(frames,path):
            if stop.is_set():
                self.fail("Encoding after stop")
            original(frames,path)
            if len(frames)==34:
                stop.set()
        with TemporaryDirectory() as temp,patch.object(t.v,"_encode",encoding):
            home=Path(temp)
            guard(book,home,t.batch.Reader(t.c.AREAS),stop)
            rows=t.readout(book,guard.status)
            self.assertTrue(stop.is_set())
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[0]["decoded"],[0,13])
            self.assertEqual(len(list(home.glob("*.mp4"))),4)
            self.assertTrue(all(r["aligned"] and r["status"]=="short_cancelled" for r in rows))
