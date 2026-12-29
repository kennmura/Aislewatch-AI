"""No services. Test temporary local uploads with controlled event callbacks."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from edge import db, flow, journey, pilot_replay, workers, vision

SHELF = [.04,.08,.29,.4]
CART = [.30,.64,.4,.32]
BOUNDARY = [.85,.05,.12,.8]


def point(kind, t=1., item="a", dest=None):
    return dict(item_id=item,kind=kind,seconds=t,source="Shelf 1",destination=dest,
                reason="Inspect the visible package.",confidence=.65,verified=False,box=[.87,.3,.07,.08])


class ReplayIntegration(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env=patch.dict(os.environ,AISLEWATCH_PHONE_ENABLED="0")
        env.start()
        self.addCleanup(env.stop)
        for key in ("AISLEWATCH_CONTROL_URL","AISLEWATCH_DEVICE_TOKEN","AISLEWATCH_OWNER_URL"):
            os.environ.pop(key,None)
        self.store=db.Storage(tmp.name)
        self.store.initialize()
        with self.store.open(True) as con:
            flow.migrate(con)
            flow.migrate(con)
        self.owner=workers.Supervisor(self.store)

    def camera(self, boundary=BOUNDARY):
        self.cid=db.uid()
        self.file=self.store.work/("upload-"+self.cid)
        shutil.copyfile(db.ROOT/"samples"/"shelf-test.mp4",self.file)
        with self.store.open(True) as con:
            now=db.stamp()
            con.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,focus,live,
                      enabled,status,created_at,updated_at,analysis)
                      VALUES(?,?,?, ?,50,'all',0,1,'processing',?,?,'pilot_basket')""",
                      (self.cid,'Shelf demo','',json.dumps(SHELF+CART),now,now))
            con.execute("INSERT INTO pilot_runs(camera_id,created_at,boundary) VALUES(?,?,?)",
                        (self.cid,now,json.dumps(boundary)))
            return dict(con.execute("SELECT * FROM cameras WHERE id=?",(self.cid,)).fetchone())

    def replay(self, stream, *, boundary=BOUNDARY, expected="complete", failure=False):
        cam=self.camera(boundary)
        def analyze(source,shelves,basket,*,stop,on_event,boundary,max_seconds):
            self.assertEqual(str(source),str(self.file))
            self.assertEqual(shelves,{"Shelf 1":SHELF})
            self.assertEqual(basket,CART)
            self.assertEqual(max_seconds,1800)
            for event in stream:
                on_event(event)
            if failure:
                raise vision.VisionError("Bad decode.")
            return dict(events=stream,duration_s=8)
        with patch.dict(sys.modules,{"edge.pilot":SimpleNamespace(analyze=analyze)}), \
                patch.object(self.owner.phone,"wake") as push, \
                patch.object(self.owner.phone,"queue") as phone, \
                patch.object(self.owner.alerts,"emit") as announce:
            self.owner._run(cam,self.file,workers.Job())
            push.assert_not_called()
            phone.assert_not_called()
            announce.assert_not_called()
        self.assertFalse(self.file.exists())
        with self.store.open() as con:
            self.assertEqual(con.execute("SELECT status FROM cameras WHERE id=?",(self.cid,)).fetchone()[0],expected)
            self.assertEqual(con.execute("SELECT finished FROM pilot_runs WHERE camera_id=?",(self.cid,)).fetchone()[0],
                             int(expected=="complete"))
            return [dict(r) for r in con.execute(
                "SELECT * FROM pilot_observations WHERE camera_id=? ORDER BY seq",(self.cid,))]

    def test_internal_only_no_boundary_and_quiet_completed(self):
        self.assertEqual(self.replay([]),[])
        rows=self.replay([point("pickup"),point("review",2)],boundary=None)
        self.assertEqual([r["result"] for r in rows],["internal","ineligible"])
        rows=self.replay([point("pickup"),point("shelf",2,dest="Shelf 2"),point("review",3)])
        self.assertEqual([r["result"] for r in rows],["internal","internal","ineligible"])
        rows=self.replay([point("pickup"),point("unresolved",2),point("review",3)])
        self.assertEqual(rows[-1]["result"],"ineligible")
        with self.store.open() as con:
            self.assertEqual(con.execute("SELECT count(*) FROM events").fetchone()[0],0)

    def test_one_local_clip_with_duplicate_and_staff_correction(self):
        events=[point("pickup"),point("review",2),point("review",2.2)]
        rows=self.replay(events)
        self.assertEqual([r["result"] for r in rows],["internal","local_inbox","duplicate"])
        eid=rows[1]["event_id"]
        self.assertGreater(rows[1]["inbox_ms"],0)
        self.assertEqual(json.loads(rows[1]["original"]),events[1])
        for suffix in (".jpg",".mp4"):
            self.assertGreater((self.store.media/(eid+suffix)).stat().st_size,50)
        with self.store.open(True) as con:
            detail=flow.details(con,eid)
            self.assertFalse(detail["has_item"])
            self.assertIsNone(detail["disposition"])
            self.assertFalse(detail["proposal"]["verified"])
            self.assertEqual(detail["proposal"]["score"],.65)
            self.assertIsNone(flow.message(con,self.owner,detail))
            with self.assertRaises(sqlite3.IntegrityError):
                con.execute("UPDATE pilot_observations SET result='corrected'")
            journey.change(con,eid,"removed","reviewer",0)
            changed=journey.change(con,eid,"basket","reviewer",1)
            self.assertEqual(changed["disposition"],"basket")
            self.assertNotEqual(changed["stage"],"closed")
            self.assertEqual(flow.details(con,eid)["proposal"],detail["proposal"])
            self.assertEqual(con.execute("SELECT original FROM pilot_observations WHERE event_id=?",
                                         (eid,)).fetchone()[0],rows[1]["original"])
            con.execute("DELETE FROM events WHERE id=?",(eid,))
            self.assertFalse(con.execute("SELECT * FROM pilot_observations WHERE event_id=?",(eid,)).fetchall())

    def test_reopens_after_removal_respects_other_item(self):
        rows=self.replay([point("pickup"),point("pickup",1.1,"b"),
                          point("basket",1.4,dest="Basket"),point("review",1.6),
                          point("shelf",1.9,"b","Shelf 2"),point("reopen",2),
                          point("review",2.2),point("review",2.4,"b")])
        self.assertEqual([r["item"] for r in rows if r["event_id"]],["a"])
        self.assertEqual(rows[3]["result"],"ineligible")
        self.assertEqual(rows[-1]["result"],"ineligible")

    def test_quiescent_copy_restore_and_reconnect(self):
        rows=self.replay([point("pickup"),point("review",2)])
        eid=rows[-1]["event_id"]
        with self.store.open() as con:
            self.assertEqual(con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0],0)
        with tempfile.TemporaryDirectory() as backup:
            root=Path(backup)/"restore"
            shutil.copytree(self.store.home,root)
            restored=db.Storage(root)
            restored.initialize()
            with restored.open(True) as con:
                flow.migrate(con)
                self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0],"ok")
                self.assertFalse(con.execute("PRAGMA foreign_key_check").fetchall())
                self.assertFalse(flow.details(con,eid)["proposal"]["verified"])
                self.assertEqual(con.execute("SELECT reviews FROM pilot_runs").fetchone()[0],1)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM pilot_observations").fetchone()[0],2)
            self.assertEqual((restored.media/(eid+".mp4")).read_bytes(),(self.store.media/(eid+".mp4")).read_bytes())


    def test_input_failure_and_clock_reset_never_mark_complete(self):
        self.assertEqual(self.replay([],expected="error",failure=True),[])
        rows=self.replay([point("pickup",2),point("review",1)],expected="error")
        self.assertEqual(rows[-1]["result"],"clock_reset")
        self.assertIsNone(rows[-1]["event_id"])

    def test_storage_failure_visible(self):
        small=SimpleNamespace(free=10)
        with patch("edge.workers.shutil.disk_usage",return_value=small),self.assertLogs("aislewatch.workers",level="ERROR"):
            rows=self.replay([point("pickup"),point("review",2)],expected="error")
        self.assertEqual(rows[-1]["result"],"clip_failed")
        self.assertFalse(list(self.store.media.iterdir()))

    def test_nonupload_path_cannot_be_opened_or_removed(self):
        cam=self.camera()
        original=self.store.home/"original.mp4"
        shutil.copyfile(self.file,original)
        with patch.dict(sys.modules,{"edge.pilot":SimpleNamespace(analyze=self.fail)}):
            self.owner._run(cam,original,workers.Job())
        self.assertTrue(original.is_file())
        with self.store.open() as con:
            self.assertEqual(con.execute("SELECT status FROM cameras WHERE id=?",(self.cid,)).fetchone()[0],"error")
        self.assertFalse(pilot_replay.private_upload(self.store,self.store.work/"upload-abc"))
        self.assertFalse(pilot_replay.private_upload(self.store,self.store.work/"other.mp4"))

    def test_nonvideo_upload_rejected(self):
        cam=self.camera()
        self.file.write_bytes(b"Plain text file, no video stream")
        self.owner._run(cam,self.file,workers.Job())
        self.assertFalse(self.file.exists())
        with self.store.open() as con:
            self.assertEqual(con.execute("SELECT status FROM cameras WHERE id=?",(self.cid,)).fetchone()[0],"error")
            self.assertEqual(con.execute("SELECT count(*) FROM events").fetchone()[0],0)

    def test_migration_restore_and_retention(self):
        self.replay([point("pickup")])
        with self.store.open(True) as con:
            con.execute("UPDATE pilot_runs SET created_at='2000-01-01T00:00:00Z'")
            journey.prune(con)
            self.assertEqual(con.execute("SELECT count(*) FROM pilot_observations").fetchone()[0],0)
            con.execute("DROP TABLE pilot_observations")
            con.execute("DROP TABLE pilot_runs")
            self.assertEqual(con.execute("SELECT count(*) FROM cameras").fetchone()[0],1)
            flow.migrate(con)
            self.assertEqual(con.execute("SELECT count(*) FROM pilot_runs").fetchone()[0],0)
            self.assertFalse(con.execute("PRAGMA foreign_key_check").fetchall())

    def test_review_after_old_clip_limit_uses_original_source_clock(self):
        cam=self.camera()
        self.file.unlink()
        # One continuous 30-second source, with an item spanning second 24.
        image=bytes([80])*vision.SIZE+bytes([128])*(vision.SIZE//2)
        video=self.store.work/"recording.mp4"
        vision._encode([image]*(30*vision.FPS),video)
        video.replace(self.file)
        observations=[point("pickup",21.8),point("review",27.2)]
        def analyze(source,shelves,basket,*,stop,on_event,**kwargs):
            for event in observations:
                on_event(event)
            return dict(events=observations,duration_s=30)
        with patch.dict(sys.modules,{"edge.pilot":SimpleNamespace(analyze=analyze)}):
            self.owner._run(cam,self.file,workers.Job())
        with self.store.open() as con:
            row=con.execute("SELECT * FROM events WHERE camera_id=?",(self.cid,)).fetchone()
            self.assertEqual(row["offset"],27.2)
            self.assertAlmostEqual(row["clip_start"],21.2)
            self.assertEqual(flow.details(con,row["id"])["proposal"]["start"],21.8)
            self.assertGreater(row["duration"],6)
            self.assertLessEqual(row["duration"],8.2)

    def test_outside_boundary_suppressed(self):
        rows=self.replay([point("pickup"),dict(point("review",2),box=[.4,.1,.1,.1])])
        self.assertEqual(rows[-1]["result"],"outside_boundary")
        self.assertIsNone(rows[-1]["event_id"])

    def test_calibration_bad_input_missing_basket_and_live_refusal(self):
        for mode,areas,boundary in (("pilot_basket",SHELF,None),("pilot_basket",SHELF+CART,CART),
                                   ("pilot_shelves",SHELF,[0,0,1,1]),("pilot_shelves",SHELF,[True]*4)):
            with self.assertRaises(ValueError):
                pilot_replay.calibration(mode,areas,boundary)
        self.assertEqual(pilot_replay.calibration("pilot_shelves",SHELF),({"Shelf 1":SHELF},None))
        cam=self.camera()
        cam["live"]=1
        with self.assertRaises(vision.VisionError):
            pilot_replay.Replay(self.store,cam,self.file,self.store.work,workers.Job().stop,None)

    def test_cancel_limits_no_clip(self):
        cam=self.camera()
        job=workers.Job()
        def halt(source,shelves,basket,*,stop,on_event,**kwargs):
            stop.set()
            on_event(point("review"))
            return {}
        with patch.dict(sys.modules,{"edge.pilot":SimpleNamespace(analyze=halt)}):
            self.owner._run(cam,self.file,job)
        with self.store.open() as con:
            self.assertEqual(con.execute("SELECT finished FROM pilot_runs").fetchone()[0],0)
            self.assertEqual(con.execute("SELECT count(*) FROM events").fetchone()[0],0)
        self.assertFalse(self.file.exists())
        with patch.object(pilot_replay,"MAX_RECORDS",1):
            self.assertEqual(len(self.replay([point("pickup"),point("review",2)],expected="error")),1)

    @unittest.skipUnless(importlib.util.find_spec("fastapi"),"Install the web runtime to check authenticated imports.")
    def test_authenticated_pilot_audit(self):
        from fastapi.testclient import TestClient
        from edge.app import create_app
        events=[point("pickup"),point("review",2)]
        def analyze(source,shelves,basket,*,stop,on_event,boundary,max_seconds):
            self.assertEqual(boundary,BOUNDARY)
            for e in events:
                on_event(e)
            return dict(events=events,duration_s=8)
        url="http://127.0.0.1:8765"
        app=create_app(self.store.home/"auth")
        with patch.dict(sys.modules,{"edge.pilot":SimpleNamespace(analyze=analyze)}), \
                TestClient(app,base_url=url,headers={"X-Aislewatch":"1","Origin":url}) as c:
            setup=dict(username="tester",password="test password!",name="Tester",store="Demo")
            self.assertEqual(c.post("/api/setup",json=setup).status_code,200)
            account=dict(username="reviewer",password="temporary password!",role="reviewer",name="Reviewer")
            self.assertEqual(c.post("/api/team",json=account).status_code,200)
            params=dict(name="Replay",analysis="pilot_shelves",zone=json.dumps(SHELF),boundary=json.dumps(BOUNDARY))
            files={"file":("sample.mp4",(db.ROOT/"samples"/"shelf-test.mp4").read_bytes(),"video/mp4")}
            bad=c.post("/api/upload",files=files,data={**params,"boundary":json.dumps(SHELF)})
            self.assertEqual(bad.status_code,422)
            res=c.post("/api/upload",files=files,data=params)
            self.assertEqual(res.status_code,200,res.text)
            audit_url="/api/cameras/"+res.json()["id"]+"/pilot"
            for _ in range(100):
                run=c.get(audit_url).json()
                if run.get("finished"):
                    break
                time.sleep(.1)
            self.assertEqual(run["kinds"],{"pickup":1,"review":1})
            self.assertEqual(run["reviews"],1)
            self.assertEqual(run["boundary"],BOUNDARY)
            entry=c.get("/api/state").json()["events"][0]
            clip="/api/events/"+entry["id"]+"/clip"
            self.assertEqual(c.get(clip).status_code,200)
            c.post("/api/logout")
            self.assertEqual(c.get(clip).status_code,401)
            self.assertEqual(c.get(audit_url).status_code,401)
            login={k:account[k] for k in ("username","password")}
            self.assertEqual(c.post("/api/login",json=login).status_code,200)
            self.assertEqual(c.get(audit_url).status_code,403)
            self.assertEqual(c.post("/api/upload",files=files,data=params).status_code,403)

    def test_cli_worker_engine_parity(self):
        from edge import pilot
        cam=self.camera()
        expected=pilot.analyze(str(self.file),{"Shelf 1":SHELF},CART,boundary=BOUNDARY,max_seconds=1800)
        with patch.object(self.owner.phone,"wake") as push:
            self.owner._run(cam,self.file,workers.Job())
            push.assert_not_called()
        with self.store.open() as con:
            run=con.execute("SELECT * FROM pilot_runs").fetchone()
            self.assertEqual(run["finished"],1)
            self.assertEqual(run["duration_s"],expected["duration_s"])
            self.assertEqual([json.loads(r[0]) for r in con.execute("SELECT original FROM pilot_observations ORDER BY seq")],
                             [pilot_replay.observation(e) for e in expected["events"]])

    def test_active_engine_callback_matches_stored_review(self):
        # Separate deterministic integration fixture. No release-set data or scores.
        from tools.pilot_validation import fixture
        from edge import pilot
        shelf=[.05,.08,.27,.60]
        basket=[.35,.70,.35,.29]
        boundary=[.35,.08,.16,.5]
        cam=self.camera(boundary)
        cam["zone"]=json.dumps(shelf+basket)
        with self.store.open(True) as con:
            con.execute("UPDATE cameras SET zone=? WHERE id=?",(cam["zone"],self.cid))
        video=self.store.work/"fixture.mp4"
        cmd=[vision.ffmpeg(),"-nostdin","-v","error","-f","rawvideo","-pix_fmt","bgr24",
             "-s","640x360","-r","12","-i","pipe:0","-c:v","libx264","-threads","1",
             "-pix_fmt","yuv420p",str(video)]
        subprocess.run(cmd,input=b"".join(im.tobytes() for t,im in fixture(31001,3)),
                       check=True,timeout=15,env=vision._env())
        expected=pilot.analyze(str(video),{"Shelf 1":shelf},basket,boundary=boundary)
        self.assertIn("review",[r["kind"] for r in expected["events"]])
        video.replace(self.file)
        with patch.object(self.owner.phone,"wake") as push,patch.object(self.owner.alerts,"emit") as alert:
            self.owner._run(cam,self.file,workers.Job())
            push.assert_not_called()
            alert.assert_not_called()
        with self.store.open() as con:
            run=con.execute("SELECT * FROM pilot_runs").fetchone()
            self.assertEqual(run["finished"],1)
            self.assertEqual(run["reviews"],1)
            self.assertEqual([json.loads(r[0]) for r in con.execute("SELECT original FROM pilot_observations ORDER BY seq")],
                             [pilot_replay.observation(e) for e in expected["events"]])
            event=con.execute("SELECT * FROM events").fetchone()
            self.assertEqual(event["kind"],"pilot_review")
            self.assertEqual(event["status"],"pending")
            self.assertFalse(flow.details(con,event["id"])["proposal"]["verified"])

if __name__=="__main__":
    unittest.main()
