"""Temporary SQLite workflow tests with no network, footage or external POS."""
from concurrent.futures import ThreadPoolExecutor
import tempfile
import time
import unittest

from edge import journey as j
from edge.db import Storage, stamp, uid


class Journey(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Storage(directory.name)
        self.store.initialize()
        with self.store.open(True) as db:
            j.migrate(db)
        self.a = self.event()

    def event(self, kind="shelf_change", camera="A", live=True,
              demo=False, old=False, start=True):
        key = uid()
        when = stamp(time.time() - (20*86400 if old else 0))
        with self.store.open(True) as db:
            db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,
                        duration,offset,demo) VALUES (?,?,?,?,?,?,8,3,?)""",
                       (key,camera,camera,kind,"view",when,int(demo)))
            if start:
                j.start(db,key,kind,live,when)
        return key

    def view(self,key=None):
        with self.store.open() as db:
            return j.describe(db,key or self.a)

    def do(self,action,key=None,revision=None,**fields):
        if revision is None:
            revision = self.view(key)["revision"]
        with self.store.open(True) as db:
            return j.change(db,key or self.a,action,"staff",revision,**fields)

    def pos(self,action="paid",sku="APPLE",ref="cart110:unit4",line="reg1.23-4"):
        with self.store.open(True) as db:
            return j.pos(db,action,"register",sku=sku,item_ref=ref,line_id=line)

    def bind(self,key=None,ref="cart110:unit4"):
        self.do("removed",key)
        return self.do("bind",key,item_ref=ref,sku="APPLE")

    def drop(self,key):
        with self.store.open(True) as db:
            db.execute("DELETE FROM events WHERE id=?", (key,))
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())

    def test_initial_observations_and_cautious_exit(self):
        kinds = {"item_removed":("removed","normal",True),
                 "item_returned":("closed","normal",False),
                 "basket_transfer":("basket","normal",True),
                 "body_transfer":("review","immediate",True),
                 "bag_transfer":("review","immediate",True),
                 "hand_to_body":("review","immediate",False),
                 "hand_to_bag":("review","immediate",False),
                 "shelf_change":("observed","normal",False),
                 "exit_crossing":("observed","normal",False)}
        for kind,expected in kinds.items():
            key = self.event(kind)
            row = self.view(key)
            self.assertEqual((row["stage"],row["priority"],row["has_item"]),expected)
            self.assertEqual(row["timeline"][0]["actor"],"Detector")
            if not row["has_item"]:
                for action in ("exit","paid","checkout"):
                    with self.assertRaises(j.JourneyError):
                        self.do(action,key)

    def test_diagram_and_settlement(self):
        self.do("removed")
        self.do("basket")
        self.do("checkout")
        self.assertEqual(self.do("unclear")["stage"],"monitoring")
        self.do("checkout")
        alert = self.do("exit")
        self.assertEqual(alert["stage"],"exit_review")
        self.assertTrue(alert["alert"])
        with self.assertRaises(j.JourneyError):
            self.do("exit")
        payment = self.do("paid")
        self.assertEqual(payment["closed_reason"],"paid")
        self.assertFalse(payment["alert"])
        self.assertEqual(payment["payment_source"],"manual")
        self.assertEqual(self.do("reopen")["priority"],"high")
        self.assertEqual(self.do("reopen")["stage"],"monitoring")
        self.assertEqual(self.do("returned")["closed_reason"],"returned")
        with self.store.open() as db:
            review = db.execute("SELECT status,revision,priority FROM events WHERE id=?", (self.a,)).fetchone()
            self.assertEqual(tuple(review),("pending",0,None))

    def test_three_review_cues_and_import_suppression(self):
        for cue in ["pocket","bag","clothing"]:
            for live in [False,True]:
                key = self.event("item_removed",live=live)
                row = self.do(cue,key)
                self.assertEqual(row["priority"],"immediate")
                self.assertEqual(row["alert"],live)
                self.assertEqual(self.do("checkout",key)["priority"],"normal")
                self.assertEqual(self.do("exit",key)["alert"],live)
                self.assertEqual(self.do("paid",key)["stage"],"closed")

    def test_payment_void_replays_and_new_line(self):
        self.bind()
        self.do("exit")
        closed = self.pos()
        self.assertEqual(closed["payment_source"],"pos")
        self.assertFalse(closed["replayed"])
        self.assertEqual(closed["revision"],self.pos()["revision"])
        with self.assertRaises(j.JourneyError):
            self.do("reopen")
        with self.assertRaises(j.JourneyError):
            self.pos(line="different")
        reversal = self.pos("void")
        self.assertTrue(reversal["alert"])
        self.assertEqual(reversal["priority"],"high")
        self.assertTrue(self.pos("void")["replayed"])
        self.assertFalse(self.pos("void")["alert"])
        self.assertEqual(self.pos()["stage"],"exit_review")
        self.pos(line="replacement")
        self.assertEqual(self.pos("void")["closed_reason"],"paid")
        self.assertFalse("unbind" in self.view()["actions"])
        with self.store.open() as db:
            self.assertNotIn("reg1.23-4",str(list(db.iterdump())))

    def test_prior_void_cannot_be_undone_by_delayed_message(self):
        self.bind()
        first = self.pos("void")
        delayed = self.pos()
        self.assertEqual(first["stage"],"removed")
        self.assertEqual(delayed["revision"],first["revision"])
        self.assertTrue(delayed["replayed"])
        self.assertEqual(self.pos(line="replacement")["stage"],"closed")
        self.assertEqual(self.pos("void",line="replacement")["stage"],"monitoring")

    def test_pos_unambiguous_unit_mapping_and_binding_correction(self):
        self.bind()
        self.do("unbind")
        self.do("bind",sku="APPLE",item_ref="cart110:unit4")
        for kwargs in (dict(sku="apple"),dict(ref="cart110"),dict(ref=""),dict(line="\n"),
                       dict(sku=" APPLE"),dict(line="x"*97),dict(action="pending")):
            with self.assertRaises(j.JourneyError):
                self.pos(**kwargs)
        other = self.event()
        with self.assertRaises(j.JourneyError):
            self.bind(other)
        self.do("bind",other,sku="APPLE",item_ref="cart110:unit5")
        self.pos()
        with self.assertRaises(j.JourneyError):
            self.pos(ref="cart110:unit5")
        self.assertEqual(self.view(other)["stage"],"removed")
        imported = self.event(live=False)
        self.bind(imported,"import-only")
        with self.assertRaises(j.JourneyError):
            self.pos(ref="import-only",line="unused")

    def test_expiration_demo_deletion_and_tombstone(self):
        for key in [self.event(demo=True),self.event(old=True)]:
            with self.assertRaises(j.JourneyError):
                self.view(key)
        self.bind()
        self.pos()
        self.drop(self.a)
        with self.assertRaises(j.JourneyError):
            self.view()
        self.bind(self.event())
        with self.assertRaises(j.JourneyError):
            self.pos()
        with self.store.open(True) as db:
            self.assertEqual(tuple(db.execute("SELECT event_id FROM journey_lines").fetchone()),(None,))
            db.execute("UPDATE journey_lines SET recorded=?", (stamp(time.time()-91*86400),))
            j.prune(db)
            self.assertIsNone(db.execute("SELECT 1 FROM journey_lines").fetchone())

    def test_view_validation_and_detach(self):
        second = self.event(camera="B")
        for bad in [self.a,self.event(),self.event(camera="B",live=False),
                    self.event(camera="B",demo=True),self.event(camera="B",old=True)]:
            with self.assertRaises(j.JourneyError):
                self.do("link",other_id=bad)
        for delta in [8,-10,float("nan"),True,"0"]:
            with self.assertRaises(j.JourneyError):
                self.do("link",other_id=second,sync_seconds=delta)
        linked = self.do("link",other_id=second,sync_seconds=-1.5)
        self.assertEqual(linked["links"],[{"camera_name":"B","event_id":second,"sync_seconds":-1.5}])
        self.assertEqual(self.view(second)["linked_to"],self.a)
        self.assertFalse(self.view(second)["actions"])
        with self.assertRaises(j.JourneyError):
            self.do("removed",second)
        with self.assertRaises(j.JourneyError):
            self.do("link",other_id=self.event(camera="B"))
        with self.assertRaises(j.JourneyError):
            self.do("link",self.event(camera="C"),other_id=second)
        self.do("unlink",other_id=second)
        self.assertIsNone(self.view(second)["linked_to"])
        self.do("link",other_id=second)
        self.drop(second)
        self.assertFalse(self.view()["links"])
        self.assertEqual(self.view()["timeline"][-1]["action"],"clip_removed")

    def test_live_alignment_and_secondary_activity_guard(self):
        old = self.event(camera="C")
        with self.store.open(True) as db:
            db.execute("UPDATE events SET created_at=? WHERE id=?", (stamp(time.time()-120),old))
        with self.assertRaises(j.JourneyError):
            self.do("link",other_id=old)
        active = self.event(camera="D")
        self.bind(active)
        with self.assertRaises(j.JourneyError):
            self.do("link",other_id=active)
        primary = self.event(camera="A",live=False)
        older = self.event(camera="C",live=False)
        with self.store.open(True) as db:
            db.execute("UPDATE events SET created_at=? WHERE id=?", (stamp(time.time()-120),older))
        self.assertEqual(len(self.do("link",primary,other_id=older)["links"]),1)

    def test_deleted_parent_releases_owned_views(self):
        others = [self.event(camera=name) for name in "BCD"]
        for other in others:
            self.do("link", other_id=other)
        self.drop(self.a)
        for other in others:
            self.assertIsNone(self.view(other)["linked_to"])
            self.assertIn("removed",self.view(other)["actions"])

    def test_rollback_and_restart(self):
        old = self.event(start=False)
        with self.store.open(True) as db:
            j.migrate(db)
            j.migrate(db)
        self.assertFalse(self.view(old)["live"])
        self.assertEqual(self.view(old)["revision"],0)
        self.bind()
        with self.assertRaises(RuntimeError):
            with self.store.open(True) as db:
                j.pos(db,"paid","register",sku="APPLE",item_ref="cart110:unit4",line_id="test")
                raise RuntimeError("Simulated abort")
        self.assertEqual(self.view()["stage"],"removed")
        with self.store.open() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM journey_lines").fetchone())
        self.pos()
        self.store.initialize()
        with self.store.open(True) as db:
            j.migrate(db)
        self.assertEqual(self.view()["payment_source"],"pos")

    def test_races_have_one_winner(self):
        def perform(action):
            try:
                return self.do(action,revision=0)["stage"]
            except j.JourneyError as exc:
                return exc.status
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(perform, ["removed","returned"]))
        self.assertEqual(results.count(409),1)
        self.assertEqual(self.view()["revision"],1)
        second = self.event()
        self.bind(second)
        with ThreadPoolExecutor(2) as pool:
            replayed = list(pool.map(lambda _: self.pos()["replayed"],range(2)))
        self.assertEqual(sorted(replayed),[False,True])
        self.assertEqual(self.view(second)["revision"],3)
