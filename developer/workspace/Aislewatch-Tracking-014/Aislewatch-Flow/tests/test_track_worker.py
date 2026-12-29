"""Integrated import, local review and additive-schema rollback in a disposable store."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from importlib.util import find_spec

from edge import db, workers, flow, journey, vision
from test_item_tracks import fixture,frame,path,A,B,C,ZONE


@unittest.skipUnless(find_spec("cv2"),"OpenCV required")
class TrackImport(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        env=patch.dict(os.environ,AISLEWATCH_PHONE_ENABLED="0",
                       AISLEWATCH_FLOW_MODELS=str(self.root/"no-models"))
        env.start()
        self.addCleanup(env.stop)
        self.store=db.Storage(self.root)
        self.store.initialize()
        with self.store.open(True) as con:
            flow.migrate(con)
            flow.migrate(con)
        self.owner=workers.Supervisor(self.store)

    def run_import(self,frames,mode="item_tracks",zone=ZONE):
        cid=db.uid()
        now=db.stamp()
        file=self.root/(cid+".mp4")
        vision._encode(frames,file)
        with self.store.open(True) as con:
            con.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,focus,live,
                      enabled,status,created_at,updated_at,analysis)
                      VALUES(?,?,?, ?,50,'all',0,1,'processing',?,?,?)""",
                      (cid,'Controlled shelf','',json.dumps(zone),now,now,mode))
            cam=dict(con.execute("SELECT * FROM cameras WHERE id=?",(cid,)).fetchone())
        with patch.object(self.owner.phone,"wake") as push:
            self.owner._run(cam,file,workers.Job())
            push.assert_not_called()
        self.assertFalse(file.exists())
        with self.store.open() as con:
            self.assertEqual(con.execute("SELECT status FROM cameras WHERE id=?",(cid,)).fetchone()[0],"complete")
            return [dict(r) for r in con.execute("SELECT * FROM events WHERE camera_id=?",(cid,))]

    def test_basket_stays_unverified_and_cascade(self):
        events=self.run_import(fixture(C))
        self.assertEqual(len(events),1)
        eid=events[0]['id']
        self.assertEqual(events[0]['kind'],'item_track')
        with self.store.open(True) as con:
            detail=flow.details(con,eid)
            self.assertFalse(detail['has_item'])
            self.assertIsNone(detail['disposition'])
            self.assertNotIn('signature',detail['proposal'])
            self.assertEqual(detail['proposal']['state'],'basket')
            self.assertFalse(detail['proposal']['verified'])
            self.assertGreater(len(detail['proposal']['points']),4)
            journey.change(con,eid,'removed','operator',0)
            current=journey.change(con,eid,'basket','operator',1)
            self.assertEqual(current['disposition'],'basket')
            self.assertNotEqual(current['stage'],'closed')
            con.execute("DELETE FROM events WHERE id=?",(eid,))
            self.assertEqual(con.execute("SELECT count(*) FROM product_tracks").fetchone()[0],0)

    def test_shelf_only_and_additive_rollback(self):
        events=self.run_import(fixture(B),"item_shelves",ZONE[:8])
        self.assertEqual(len(events),1)
        eid=events[0]["id"]
        with self.store.open(True) as con:
            self.assertEqual(flow.details(con,eid)['proposal']['destination'],'Shelf 2')
            self.assertEqual(journey.change(con,eid,'returned','operator',0)['disposition'],'shelf')
            # Simulate rolling back just the new optional projection on a disposable copy.
            con.execute("DROP TABLE product_tracks")
            self.assertEqual(journey.describe(con,eid)['stage'],'closed')
            flow.migrate(con)
            self.assertNotIn('proposal',flow.details(con,eid))
            self.assertEqual(flow.details(con,eid)['disposition'],'shelf')

    def test_two_products_must_be_verified_independently(self):
        a=[(x,36) for x,y in path(B)]
        b=[(x,y+21 if i<8 else y+5) for i,(x,y) in enumerate(path(C))]
        events=self.run_import([frame((p,0),(q,1)) for p,q in zip(a,b)])
        self.assertEqual(len(events),2)
        with self.store.open(True) as con:
            rows=[flow.details(con,e['id']) for e in events]
            self.assertEqual(sorted(r['proposal']['state'] for r in rows),['basket','shelf'])
            journey.change(con,events[0]['id'],'returned','operator',0)
            self.assertIsNone(flow.details(con,events[1]['id'])['disposition'])

    def test_shelf_change_does_not_claim_pickup(self):
        events=self.run_import([frame((A,0))]*6+[frame()]*10)
        self.assertEqual([e["kind"] for e in events],["shelf_check"])
        with self.store.open() as con:
            detail=flow.details(con,events[0]['id'])
            self.assertNotIn("proposal",detail)
            self.assertFalse(detail['has_item'])

    def test_quiet_video_in_all_lab_modes(self):
        for mode in ("temporal_ml","interaction_ml","ensemble_ml"):
            with self.subTest(mode=mode):
                self.assertEqual(self.run_import([frame((A,0))]*25,mode,[0,0,1,1]),[])
