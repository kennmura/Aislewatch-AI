"""Generated data, no browser, production event or user."""
from unittest import TestCase
from .session import Session,f
import json

class Scope(TestCase):
    def setUp(self):
        self.t=0.
        self.rows={i:[dict(clip=1,anchor=dict(x=i/3,y=.4))] for i in [1,2]}
        self.s=Session({1:"placeholder"},self.rows,clock=lambda:self.t)
        self.addCleanup(self.s.close)

    def clip(self,i=1,rev=0):
        return self.s.handle(dict(op="clip",episode=i,part=0,revision=rev))

    def review(self,v,i=1,rev=0,status="dismissed"):
        return self.s.handle(dict(op="review",episode=i,revision=rev,view=v,status=status))

    def status(self,i=1):
        return self.s.db.execute("SELECT status FROM events WHERE id=?",(self.s.ids[i],)).fetchone()[0]

    def test_reused_key_and_same_creation(self):
        v=self.clip()["view"]
        self.s.drop_generated(1)
        f.add(self.s.db,1101,"item_track",age=601)
        self.s.db.commit()
        self.assertIn("error",self.review(v))
        self.assertEqual("pending",self.status())
        self.assertEqual("pending",self.status(2))
        self.assertIn("error",self.clip(2))
        self.assertFalse(self.s.clips)

    def test_changed_creation(self):
        self.s.drop_generated(1)
        f.add(self.s.db,1101,"item_track",age=71)
        self.s.db.commit()
        self.assertEqual(self.clip(),{"error":"unavailable"})
        self.assertEqual(self.s.cards()["cards"],[])

    def test_scope_removed(self):
        v=self.clip(2)["view"]
        with self.s.db:
            self.s.db.execute("DELETE FROM backlog_scope WHERE event=?",(self.s.ids[1],))
        self.assertIn("error",self.review(v,2))
        self.assertIn("error",self.clip(2))
        self.assertEqual("pending",self.status(2))

    def test_rolling_retention(self):
        v=self.clip()["view"]
        days=self.s.db.execute("SELECT retention_days FROM settings WHERE singleton=1").fetchone()[0]
        self.t=days*86400-601.5 # product 2 ages out first
        self.assertIn("error",self.clip())
        self.assertIn("error",self.review(v))
        self.assertEqual("pending",self.status())
        self.assertFalse(self.s.clips)

    def test_stale_view(self):
        v=self.clip()["view"]
        self.t+=60
        self.assertIn("error",self.review(v))
        next_view=self.clip()["view"]
        self.assertIn("error",self.review(v))
        self.assertNotIn("error",self.review(next_view))
        self.assertIn("error",self.review(next_view))

    def test_switch_scope(self):
        one=self.clip()["view"]
        two=self.clip(2)["view"]
        self.assertIn("error",self.review(one))
        self.assertIn("error",self.review(two))
        self.assertIn("error",self.review(one,2))
        self.assertNotIn("error",self.review(two,2))
        self.assertEqual(self.status(),"pending")
        self.assertEqual(self.status(2),"dismissed")
        self.s.check()

    def test_missing_anchor(self):
        for value in [None,dict(x=0,y=0),dict(x=.1,y=float("nan")),dict(x=2,y=.2),dict(x=True,y=.2)]:
            self.rows[1][0]["anchor"]=value
            view=self.clip()
            self.assertFalse(view["localized"])
            self.assertIn("error",self.review(view["view"]))
        self.assertNotIn("error",self.review(view["view"],status="uncertain"))
        self.assertEqual(self.status(),"uncertain")

    def test_conflict(self):
        view=self.clip()
        with self.s.db:
            self.s.db.execute("UPDATE events SET revision=revision+1 WHERE id=?",(self.s.ids[1],))
        self.assertIn("error",self.review(view["view"]))
        self.assertIn("error",self.clip())
        self.assertEqual(self.status(),"pending")

    def test_bad_input(self):
        self.assertNotIn(f.SENSITIVE,json.dumps(self.s.cards()))
        for bad in [None,dict(op="expire"),dict(op="load",path="x"),dict(op="reset"),dict(op="revoke"),
                    dict(op="clip",episode=True,part=0,revision=0),dict(op="clip",episode=2,part=-1,revision=0)]:
            self.assertIn("error",self.s.handle(bad))
        self.assertIn("error",self.clip(1101))
        self.assertIn("error",self.clip(1,True))
        self.assertIn("error",self.review(self.clip()["view"],status="paid"))
        self.assertEqual(self.status(),"pending")

    def test_revoke(self):
        v=self.clip()["view"]
        self.s.revoke()
        self.assertIn("error",self.review(v))
        self.assertIn("error",self.clip(2))
        self.assertEqual(self.status(),"pending")

    def test_missing_media(self):
        self.s.clips.clear()
        self.assertIn("error",self.clip())
