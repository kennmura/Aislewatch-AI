"""Boundaries on local marker sightings. No detector score or qualifications."""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from . import batch as b, clips as c, replay as r

def simulate(ticks,areas=c.AREAS):
    observer=b.Observer(areas)
    out=[]
    for i,points in enumerate(ticks):
        cue=observer.step(points,i)
        if cue:
            out.append(cue["observations"])
    observer.finish()
    return out


def track(points):
    return [[(17,*p)] if p else [] for p in points]


class Batches(TestCase):
    def test_independent_units(self):
        forward=[[(i,*pt) for i,pt in frame] for frame in c.schedule("together")]
        events=simulate(forward)
        self.assertEqual(events,simulate([pts[::-1] for pts in forward]))
        self.assertEqual([len(group) for group in events],[2,2,1,1])
        self.assertEqual([[r["episode"] for r in rows] for rows in events],[[1,2],[1,2],[2],[2]])
        self.assertEqual([v["action"] for rows in events for v in rows],
             ["shelf_exit","shelf_exit","shelf_seen","basket_seen","basket_exit","shelf_seen"])

    def test_interrupt_only_one(self):
        points=[[(i,*pt) for i,pt in f] for f in c.schedule("together")]
        points[12]=points[12][1:]
        events=simulate(points)
        self.assertEqual([r["action"] for rows in events for r in rows if r["episode"]==1],
                         ["shelf_exit","gap"])
        self.assertEqual([r["action"] for rows in events for r in rows if r["episode"]==2],
                         ["shelf_exit","basket_seen","basket_exit","shelf_seen"])

    def test_direct(self):
        # Adjacent shelf and basket. Same moment, one clip and two ordered facts.
        groups=simulate(track([(.28,.35)]*4+[(.50,.35)]*4),
                         [.1,.1,.3,.4,.4,.1,.3,.4])
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0],[dict(episode=1,action="shelf_exit",zone=1,tick=4),
                                    dict(episode=1,action="basket_seen",zone=2,tick=4)])

    def test_missing_never_relinks(self):
        motion=track([c.A]*5+[(.36,.26)]*4+[None]+[(.55,.26)]*5+[c.B]*5)
        for missing in ([],[(17,.44,.26),(17,.54,.77)],[(31,.44,.26)],[(17,.44,.79)]):
            motion[9]=missing
            self.assertEqual([r["action"] for g in simulate(motion) for r in g],["shelf_exit","gap"])

    def test_no_new_departure_on_presence(self):
        self.assertEqual(simulate(track([None]*4+[(.5,.26)]*3+[c.B]*5)),[])
        self.assertEqual(simulate(track([c.A]*8)),[])

    def test_budget(self):
        for bad in [[(1,float("nan"),.3)],[(True,.5,.5)],[(1,1.1,.3)],
                    [(i,.1,.3) for i in range(b.MAX_UNITS+1)]]:
            with self.assertRaises(c.v.VisionError):
                simulate([bad])
        for invalid in (True,-1,2):
            with self.assertRaises(c.v.VisionError):
                b.Observer(c.AREAS).step([],invalid)
        s=b.Observer(c.AREAS)
        for t in range(c.v.FPS*60):
            s.step([],t)
        with self.assertRaises(c.v.VisionError):
            s.step([],300)
        with self.assertRaises(c.v.VisionError):
            s.step([],0)
        with patch.object(c.v,"FILE_EVENTS",1),self.assertRaises(c.v.VisionError):
            simulate(track(c.ONE))

    def test_camera_isolation(self):
        a=track(c.ONE)
        self.assertEqual(len(simulate(a[:12])),1)
        self.assertEqual(simulate(a[12:]),[])
        # Seeing a marker on the destination camera cannot bind an earlier movement.
        self.assertEqual(simulate(track([(.55,.26)]*6+[c.B]*6)),[])

    def test_cancellation(self):
        stop=Event()
        calls=[]
        def read(*args):
            for i,obs in enumerate(c.schedule("together")):
                if i==10:
                    stop.set()
                yield c.frame(obs,i)
        with TemporaryDirectory() as tmp,patch.object(c.v,"_frames",read),patch.object(
                c.v,"_encode",side_effect=AssertionError):
            c.v.run("fixture",False,c.AREAS,50,Path(tmp),stop,lambda img:None,
                    calls.append,lambda status:None,cue_detector=b.Reader(c.AREAS))
            self.assertFalse(calls)
            self.assertFalse(list(Path(tmp).iterdir()))


class Storage(TestCase):
    def test_rollback_and_replay(self):
        book=r.Notebook()
        self.addCleanup(book.db.close)
        one=dict(episode=1,action="shelf_exit",zone=1,tick=8)
        with TemporaryDirectory() as tmp:
            poster=Path(tmp)/"generated.jpg"
            poster.write_bytes(b"fixture")
            with patch.object(book,"check_file",return_value=(0,15,Path(tmp)/"clip.mp4")):
                e=dict(kind="tag_review",features=None,poster=poster,decision_tick=10,
                       observations=[one,dict(one,episode=2,action="not-supported")])
                with self.assertRaises(ValueError):
                    book.submit(e)
                for table in ("notes","footage"):
                    self.assertEqual(book.db.execute("SELECT count(*) FROM "+table).fetchone()[0],0)
                e["observations"]=[one,dict(one,episode=2)]
                book.submit(e)
                with self.assertRaises(sqlite3.IntegrityError):
                    book.submit(e)
                self.assertEqual(book.db.execute("SELECT count(*) FROM footage").fetchone()[0],1)
                self.assertEqual(book.db.execute("SELECT count(*) FROM notes").fetchone()[0],2)
