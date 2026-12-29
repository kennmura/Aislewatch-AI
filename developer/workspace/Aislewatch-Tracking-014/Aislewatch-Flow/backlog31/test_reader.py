"""Local generated-only regressions. No application, file database or network."""
import json
import sqlite3
from unittest import TestCase

from .fixture import NOW,SENSITIVE,fixture,backlog,baseline_rows,key,add,include
from .reader import Reader,RefreshRequired,LIFETIME,MAX_PAGE,MAX_CURSORS


def ids(page):
    return [e["id"] for e in page["rows"]]


class QueueTests(TestCase):
    def setUp(self):
        self.db=fixture()
        self.addCleanup(self.db.close)
        self.wall=NOW
        self.tick=0
        self.reader=Reader(self.db,wall=lambda:self.wall,monotonic=lambda:self.tick)
        self.read=self.reader.read

    def seed(self,n):
        for i in range(1,n+1):
            add(self.db,i)
        self.db.commit()

    def test_retained_tasks_beyond_original_slice(self):
        backlog(self.db)
        legacy=baseline_rows(self.db)
        self.assertEqual(len(legacy),1000)
        self.assertFalse(any(e["id"] in (key(1),key(2)) for e in legacy))
        p=self.read("pending",size=1)
        self.assertEqual(p["counts"],dict(all=1002,pending=1,reviewed=1001,unplaced=1))
        self.assertEqual(ids(p),[key(1)])
        self.assertIsNone(p["next"])
        self.assertEqual(self.read("unplaced",size=1)["rows"],
                         [dict(id=key(2),status="dismissed",unplaced=True)])

    def test_tied_clocks_complete_unique_walk_is_read_only(self):
        self.seed(1002)
        before=self.db.total_changes
        self.db.execute("PRAGMA query_only=ON")
        cursor=None
        seen=[]
        for _ in range(28):
            page=self.read("all",size=37,cursor=cursor)
            self.assertFalse(page["refresh_needed"])
            self.assertLessEqual(len(ids(page)),37)
            seen.extend(ids(page))
            cursor=page["next"]
            if not cursor:
                break
        self.assertIsNone(cursor)
        self.assertEqual(seen,[key(i) for i in range(1002,0,-1)])
        self.assertEqual(len(seen),len(set(seen)))
        self.assertEqual(before,self.db.total_changes)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM users").fetchone()[0],0)

    def test_page_and_tab_limits(self):
        self.seed(MAX_PAGE+1)
        self.assertEqual(len(ids(self.read("all"))),25)
        self.assertEqual(len(ids(self.read("all",size=MAX_PAGE))),100)
        for size in (0,-1,101,"1",True,1.,None):
            with self.assertRaises(ValueError):
                self.read("pending",size=size)
        for tab in ("",None,["all"],"new","All"):
            with self.assertRaises(ValueError):
                self.read(tab)

    def test_one_use_cursor_bound_to_reader_tab_and_page_size(self):
        self.seed(4)
        c=self.read("all",size=2)["next"]
        for token in (0,"","x"*32,False,[]):
            with self.assertRaises(RefreshRequired):
                self.read("all",size=2,cursor=token)
        for read,tab,size in ((self.read,"reviewed",2),(self.read,"all",1),
                              (Reader(self.db,wall=lambda:NOW).read,"all",2)):
            with self.assertRaises(RefreshRequired):
                read(tab,size=size,cursor=c)
        self.assertEqual(ids(self.read("all",size=2,cursor=c)),[key(2),key(1)])
        with self.assertRaises(RefreshRequired):
            self.read("all",size=2,cursor=c)

    def test_eviction_and_fixed_deadline(self):
        self.seed(5)
        cs=[self.read("all",size=1)["next"] for _ in range(MAX_CURSORS+1)]
        with self.assertRaises(RefreshRequired):
            self.read("all",size=1,cursor=cs[0])
        self.tick=LIFETIME-1
        c=self.read("all",size=1,cursor=cs[-1])["next"]
        self.tick=LIFETIME
        with self.assertRaises(RefreshRequired):
            self.read("all",size=1,cursor=c)

    def test_purged_marker_and_reused_id_plus_early_and_backdated_inserts(self):
        self.seed(6)
        first=self.read("pending",size=2)
        self.assertEqual(ids(first),[key(6),key(5)])
        self.db.executemany("DELETE FROM events WHERE id=?",[(key(5),),(key(3),)])
        add(self.db,3)
        add(self.db,7,age=1)
        add(self.db,8,age=800)
        self.db.commit()
        a=self.read("pending",size=2,cursor=first["next"])
        b=self.read("pending",size=2,cursor=a["next"])
        self.assertTrue(a["refresh_needed"] and b["refresh_needed"])
        self.assertEqual(ids(a)+ids(b),[key(4),key(2),key(1)])
        self.assertIsNone(b["next"])
        self.assertEqual(b["counts"]["all"],7)
        self.assertEqual(ids(self.read("pending")),[key(i) for i in [7,6,4,3,2,1,8]])

    def test_rolling_retention_rechecked_without_physical_purge_or_writes(self):
        add(self.db,1,age=14*86400)
        add(self.db,2,age=100)
        self.db.commit()
        c=self.read("all",size=1)["next"]
        self.assertIsNotNone(c)
        self.wall+=1
        page=self.read("all",size=1,cursor=c)
        self.assertEqual(ids(page),[])
        self.assertTrue(page["refresh_needed"])
        self.assertEqual(page["counts"]["all"],1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM events").fetchone()[0],2)

    def test_retention_and_scope_change_during_paging(self):
        self.seed(3)
        add(self.db,4,age=2*86400)
        self.db.commit()
        c=self.read("all",size=1)["next"]
        self.db.execute("UPDATE settings SET retention_days=1")
        self.db.execute("DELETE FROM backlog_scope WHERE event IN (?,?)",(key(1),key(2)))
        include(self.db,2)
        self.db.commit()
        last=self.read("all",size=1,cursor=c)
        self.assertTrue(last["refresh_needed"])
        self.assertEqual(ids(last),[])
        self.assertEqual(ids(self.read("all")),[key(3),key(2)])

    def test_summary_and_pages_exclude_unscoped_demo_future_expired_and_private_fields(self):
        add(self.db,1,"item_removed",in_scope=False)
        add(self.db,2,"item_removed",demo=1)
        add(self.db,3,"item_removed",age=-1)
        add(self.db,4,"item_removed",age=14*86400+1)
        self.db.commit()
        self.assertEqual(self.read("all")["counts"],dict(all=0,pending=0,reviewed=0,unplaced=0))
        add(self.db,5)
        add(self.db,6)
        self.db.commit()
        a=self.read("all",size=1)
        add(self.db,7,"item_removed",in_scope=False)
        self.db.commit()
        b=self.read("all",size=1,cursor=a["next"])
        self.assertFalse(b["refresh_needed"])
        self.assertEqual(ids(a)+ids(b),[key(6),key(5)])
        for p in (a,b):
            self.assertEqual(set(p),{"tab","rows","counts","next","refresh_needed"})
            self.assertEqual(p["counts"],dict(all=2,pending=2,reviewed=0,unplaced=0))
            self.assertTrue(all(type(n) is int for n in p["counts"].values()))
            self.assertEqual(set(p["rows"][0]),{"id","status","unplaced"})
            self.assertNotIn(SENSITIVE,json.dumps(p))
        with self.assertRaises(ValueError):
            baseline_rows(self.db)

    def test_linked_views_and_repeat_sightings_do_not_add_pickups(self):
        for i in range(1,5):
            add(self.db,i,"item_removed")
        self.db.execute("INSERT INTO journey_links VALUES(?,?,0)",(key(1),key(2)))
        self.db.executemany("INSERT INTO unit_sightings VALUES(?,?)",
                            [(key(i),key(3)) for i in [3,4]])
        self.db.commit()
        self.assertEqual(ids(self.read("unplaced")),[key(3),key(1)])
        self.assertEqual(self.read("pending")["counts"]["pending"],4)
        self.db.execute("DELETE FROM events WHERE id IN (?,?)",(key(1),key(3)))
        self.db.commit()
        self.assertEqual(ids(self.read("unplaced")),[key(4),key(2)])

    def test_dismissed_pickup_proposals_basket_and_shelf(self):
        for i,(kind,status) in enumerate([
             ("item_removed","dismissed"),("pilot_review","flagged"),
             ("pilot_review","dismissed"),("item_track","uncertain"),
             ("basket_transfer","pending"),("item_returned","pending")],1):
            add(self.db,i,kind,status)
        self.db.commit()
        self.assertEqual(ids(self.read("unplaced")),[key(4),key(2),key(1)])
        self.assertEqual(ids(self.read("pending")),[key(6),key(5)])
        c=self.read("unplaced",size=1)["next"]
        self.db.execute("UPDATE journeys SET stage='closed',closed_reason='returned' WHERE event_id=?",
                        (key(1),))
        self.db.execute("UPDATE events SET status='dismissed' WHERE id=?",(key(2),))
        self.db.commit()
        page=self.read("unplaced",size=1,cursor=c)
        self.assertTrue(page["refresh_needed"])
        self.assertEqual(ids(page),[])
        self.assertEqual(page["counts"]["unplaced"],1)

    def test_offsetting_status_corrections_still_signal_refresh(self):
        self.seed(3)
        add(self.db,4,status="flagged")
        self.db.commit()
        a=self.read("pending",size=1)
        self.db.execute("UPDATE events SET status='flagged' WHERE id=?",(key(2),))
        self.db.execute("UPDATE events SET status='pending' WHERE id=?",(key(4),))
        self.db.commit()
        b=self.read("pending",size=1,cursor=a["next"])
        self.assertEqual(a["counts"],b["counts"])
        self.assertTrue(b["refresh_needed"])
        self.assertEqual(ids(b),[key(1)])
        self.assertEqual(ids(self.read("pending")),[key(4),key(3),key(1)])

    def test_invalid_input_refused_and_read_transaction_closed(self):
        add(self.db,-1)
        with self.assertRaises(ValueError):
            self.read("pending")
        self.assertTrue(self.db.in_transaction)
        self.db.commit()
        with self.assertRaises(ValueError):
            self.read("pending")
        self.assertFalse(self.db.in_transaction)
        for bad in (0,91):
            self.db.execute("UPDATE settings SET retention_days=?",(bad,))
            self.db.commit()
            with self.assertRaisesRegex(ValueError,"Invalid retention"):
                self.read("all")
            self.assertFalse(self.db.in_transaction)
        raw=sqlite3.connect(":memory:")
        self.addCleanup(raw.close)
        with self.assertRaises(ValueError):
            Reader(raw)
