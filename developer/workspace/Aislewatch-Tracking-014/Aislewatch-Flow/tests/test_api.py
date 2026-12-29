"""Local API and integration smoke tests. No physical cameras are contacted."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from edge.app import create_app, COOKIE
from edge.db import ROOT, stamp
from edge.reset_password import reset
from edge import vision


class LocalAPI(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for key in ("AISLEWATCH_CONTROL_URL", "AISLEWATCH_DEVICE_TOKEN", "AISLEWATCH_POSE_MODEL"):
            os.environ.pop(key, None)
        self.app = create_app(self.home)
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8765",
                                 headers={"X-Aislewatch":"1", "Origin":"http://127.0.0.1:8765"})
        self.c = self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.owner = dict(username="isabel",password="only for testing!",store="Shop",name="Isabel")
        self.reviewer = dict(role="reviewer",username="jon",password="review account",name="Jon")

    def setup_shop(self, demo=False):
        resp = self.c.post("/api/setup",json=dict(**self.owner,demo=demo))
        self.assertEqual(resp.status_code,200,resp.text)
        self.assertEqual(resp.json()["user"]["role"],"owner")
        return resp.json()["user"]

    def state(self):
        return self.c.get("/api/state").json()

    def login(self, data):
        return self.c.post("/api/login",json={"username": data["username"], "password":data["password"]})

    def test_auth_and_recovery(self):
        self.assertTrue(self.c.get("/api/session").json()["setup_required"])
        self.assertEqual(self.c.get("/api/state").status_code,401)
        self.assertEqual(self.c.get("/api/state",headers={"host":"other.domain"}).status_code,403)
        for header in ({"X-Aislewatch":""},{"Origin":"https://elsewhere.invalid"}):
            self.assertEqual(self.c.post("/api/setup",headers=header,json=self.owner).status_code,403)
        res = self.c.post("/api/setup",json={**self.owner,"password":"testxyz"})
        self.assertEqual(res.status_code,422)
        self.assertNotIn("testxyz",res.text)
        user = self.setup_shop()
        self.assertEqual(self.c.post("/api/setup",json=self.owner).status_code,409)
        session = self.c.cookies[COOKIE]
        self.assertEqual(self.c.delete("/api/team/"+user["id"]).status_code,400)
        self.assertEqual(self.c.post("/api/password",json={
            "current_password":self.owner["password"], "password":"new-password-here"}).status_code,200)
        self.assertNotEqual(self.c.cookies[COOKIE],session)
        self.assertEqual(self.c.post("/api/logout").status_code,200)
        self.assertEqual(self.login(self.owner).status_code,401)
        self.owner["password"] = "new-password-here"
        self.assertEqual(self.login(self.owner).status_code,200)
        reset(self.home,"ISABEL","changed via recovery")
        self.assertEqual(self.c.get("/api/state").status_code,401)
        self.assertEqual(self.login(self.owner).status_code,401)
        self.owner["password"] = "changed via recovery"
        self.assertEqual(self.login(self.owner).status_code,200)
        self.assertNotIn(self.owner["password"],self.c.get("/api/audit").text)

    def test_sample_workflow_and_team_permissions(self):
        self.setup_shop(True)
        sample = self.state()
        self.assertEqual(len(sample["events"]),8)
        self.assertEqual(len(sample["cameras"]),4)
        self.assertEqual(sample["events"][0]["camera_name"],"Beverage aisle")
        prefix = "/api/events/"+sample["events"][0]["id"]
        self.assertEqual(self.c.get(prefix+"/clip",headers={"Range":"bytes=0-39"}).status_code,206)
        self.assertTrue(self.c.get(prefix+"/poster").content.startswith(b"\xff\xd8"))
        account = self.c.post("/api/team",json=self.reviewer).json()
        self.assertNotIn("password",account)
        with self.assertRaises(ValueError):
            reset(self.home,"jon","cannot reset reviewer")
        self.c.post("/api/logout")
        self.assertEqual(self.c.get(prefix+"/poster").status_code,401)
        self.assertEqual(self.login(self.reviewer).status_code,200)
        reviewer_session = self.c.cookies[COOKIE]
        self.assertEqual(self.c.get("/api/team").status_code,403)
        self.assertEqual(self.c.get("/api/export.csv").status_code,403)
        self.assertEqual(self.c.post("/api/clear-demo").status_code,403)
        self.assertEqual(self.c.delete(prefix).status_code,403)
        self.assertEqual(self.c.patch("/api/settings",json={"retention_days":2}).status_code,403)
        self.assertEqual(self.c.post("/api/train").status_code,403)
        review = {"notes":"=sum(1,2)","status":"flagged","revision":0}
        self.assertEqual(self.c.post(prefix+"/review",json=review).json()["revision"],1)
        self.assertEqual(self.c.post(prefix+"/review",json=review).status_code,409)
        self.c.cookies.clear()
        self.assertEqual(self.login(self.owner).status_code,200)
        self.assertIn("'=sum",self.c.get("/api/export.csv").text)
        self.assertEqual(self.c.post("/api/train").json(),{"trained":False,"examples":0})
        self.assertEqual(self.c.delete("/api/team/"+account["id"]).status_code,200)
        self.assertEqual(self.c.post("/api/clear-demo").status_code,200)
        self.assertEqual(self.state()["events"],[])
        self.c.cookies.clear()
        self.c.cookies.set(COOKIE,reviewer_session)
        self.assertEqual(self.c.get("/api/state").status_code,401)

    def test_upload_real_analysis_expiry_and_deletion(self):
        self.setup_shop()
        fixture = (ROOT/"samples"/"shelf-test.mp4").read_bytes()
        for iteration in range(2):
            response = self.c.post("/api/upload",data={"name":"Record","zone":"[0,0,1,1]"},
                                   files={"file":("test.mp4",fixture,"video/mp4")})
            self.assertEqual(response.status_code,200,response.text)
            cid = response.json()["id"]
            deadline = time.monotonic()+25
            while time.monotonic()<deadline:
                state = self.state()
                if state["cameras"][-1]["status"] in ("error","complete"):
                    break
                time.sleep(.1)
            self.assertEqual(state["cameras"][-1]["status"],"complete")
            self.assertEqual(len(state["events"]),1)
            event = state["events"][0]
            self.assertEqual(event["kind"],"shelf_change")
            self.assertTrue(self.c.get("/api/cameras/"+cid+"/preview").content.startswith(b"\xff\xd8"))
            self.assertEqual(self.c.delete("/api/cameras/"+cid).status_code,200)
            key = event["id"]
            self.assertIn(b"ftyp",self.c.get("/api/events/"+key+"/clip").content[:32])
            self.assertTrue((self.home/"events"/(key+".mp4")).is_file())
            if iteration == 0:
                self.assertEqual(self.c.delete("/api/events/"+key).status_code,200)
            else:
                with self.app.state.storage.open(True) as db:
                    db.execute("UPDATE events SET created_at=?", (stamp(time.time()-2*86400),))
                self.assertEqual(self.c.patch("/api/settings",json={"retention_days":1}).status_code,200)
            self.assertEqual(self.c.get("/api/events/"+key+"/clip").status_code,404)
            self.assertEqual(list((self.home/"events").iterdir()),[])
            self.assertEqual(list((self.home/"work").iterdir()),[])

    @patch("edge.workers.vision.run")
    def test_camera_perimeter_and_lifecycle(self,run):
        self.setup_shop()
        def synthetic_run(source,live,zone,sensitivity,workdir,stop,on_frame,on_event,on_status):
            on_status("online")
            on_frame(b"test")
            stop.wait(10)
        run.side_effect = synthetic_run
        for url in ("http://192.168.1.8", "rtsp://127.0.0.1/", "rtsp://camera.local",
                    "rtsp://169.254.169.254:55", "rtsp://8.8.8.8/", "rtsp://192.168.0.1:99999/",
                    "rtsp://192.168.1.2/foo'bar", "rtsp://192.168.1.2/café") :
            self.assertEqual(self.c.post("/api/cameras",json={"url":url,"name":"a"}).status_code,400)
        camera = {"name":"Camera 1", "url":"rtsp://reader:secretpass@192.168.1.2:554/stream"}
        response = self.c.post("/api/cameras",json=camera)
        self.assertEqual(response.status_code,200,response.text)
        self.assertNotIn("secretpass",response.text)
        self.assertNotIn("secretpass",self.c.get("/api/state").text)
        self.assertNotIn("secretpass",self.c.get("/api/audit").text)
        with self.app.state.storage.open() as db:
            encrypted = db.execute("SELECT uri FROM cameras").fetchone()[0]
            self.assertNotIn(b"secretpass",encrypted)
            self.assertEqual(self.app.state.storage.cipher.decrypt(encrypted).decode(),camera["url"])
        prefix = "/api/cameras/"+response.json()["id"]
        self.assertEqual(self.c.patch(prefix,json={"zone":[0.1,0,1,1]}).status_code,422)
        self.assertEqual(self.c.patch(prefix,json={"name":"Aisle","zone":[0,0,.6,.9]}).json()["zone"],[0,0,.6,.9])
        self.assertEqual(self.c.post(prefix+"/stop").json()["status"],"paused")
        self.assertEqual(self.c.post(prefix+"/start").json()["status"],"connecting")
        self.assertEqual(self.c.delete(prefix).status_code,200)
        self.assertEqual(self.state()["cameras"],[])
        self.assertTrue(run.called)

    def test_training_and_entitlements(self):
        self.setup_shop()
        with patch("edge.app.entitlement", return_value={"allowed":False,"camera_limit":0}):
            self.assertEqual(self.c.post("/api/cameras",json={
                "name":"Camera","url":"rtsp://192.168.1.1/"}).status_code,403)
        with self.app.state.storage.open(True) as db:
            for i in range(20):
                db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,offset,
                              status,features) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (f"test{i}","test","Record","shelf_change","test",stamp(),6,2,
                     "flagged" if i%2 else "dismissed",json.dumps({k:.9 if i%2 else .1 for k in vision.FIELDS})))
        self.assertEqual(self.c.post("/api/train").json(),{"trained":True,"examples":20})
        trained = self.state()
        self.assertTrue(trained["model_trained"])
        by_id = {e["id"]:e for e in trained["events"]}
        self.assertGreater(by_id["test1"]["priority"], by_id["test0"]["priority"])
        self.c.post("/api/events/test1/review",json={"status":"pending"})
        self.assertFalse(self.state()["model_trained"])


if __name__ == "__main__":
    unittest.main()
