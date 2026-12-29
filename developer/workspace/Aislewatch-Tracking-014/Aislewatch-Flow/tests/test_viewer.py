"""Owner-only clip access via a simulated private HTTPS proxy. No provider calls."""
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from edge.app import create_app, COOKIE as LOCAL_COOKIE
from edge.db import ROOT, stamp, uid
from edge.viewer import COOKIE, token_digest


ORIGIN = "https://shop.private.test:8443"
PROXY = {"X-Forwarded-Proto":"https", "Origin":ORIGIN, "X-Aislewatch":"1"}
LOCAL = "http://127.0.0.1:8765"


class PhoneViewer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for key in list(os.environ):
            if key.startswith("AISLEWATCH_"):
                del os.environ[key]
        os.environ.update(AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_OWNER_URL=ORIGIN,
                          AISLEWATCH_PUSHOVER_TOKEN="T"*30, AISLEWATCH_PUSHOVER_USER="U"*30)
        self.app = create_app(tmp.name)
        self.app.state.workers.phone.transport = httpx.MockTransport(self.fail)
        self.storage = self.app.state.storage
        self.client = TestClient(self.app, base_url=ORIGIN, client=("127.0.0.1", 1234), headers=PROXY)
        self.c = self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.desktop = TestClient(self.app, base_url=LOCAL, headers={"Origin":LOCAL, "X-Aislewatch":"1"})
        self.addCleanup(self.desktop.close)
        self.owner = {"username":"alex", "password":"synthetic owner test"}
        self.assertEqual(self.desktop.post("/api/setup", json={**self.owner,
                        "store":"Test", "name":"Alex"}).status_code, 200)
        self.key = uid()
        self.path = "/viewer/events/" + self.key
        self.clip = self.path + "/clip"
        self.media = (ROOT / "samples/shelf-test.mp4").read_bytes()
        (self.storage.media / (self.key + ".mp4")).write_bytes(self.media)
        with self.storage.open(True) as db:
            db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,
                        offset,notes) VALUES(?, 'cam', 'Aisle', 'shelf_change', 'Changed', ?, 8, 3, 'private')""",
                       (self.key, stamp()))

    def login(self):
        res = self.c.post("/viewer/login", json=self.owner)
        self.assertEqual(res.status_code, 200, res.text)
        header = res.headers["set-cookie"].lower()
        for value in ("secure", "httponly", "samesite=strict", "path=/", "max-age=900"):
            self.assertIn(value, header)
        return self.c.cookies[COOKIE]

    def test_public_shell_and_private_video(self):
        res = self.c.get("/", headers={"Sec-Fetch-Site":"cross-site"})
        self.assertEqual(res.status_code, 200)
        self.assertIn("viewer/assets/viewer.js", res.text)
        for asset in ["viewer.css", "viewer.js", "mark.svg", "Inter_400Regular.ttf", "Inter_700Bold.ttf"]:
            self.assertEqual(self.c.get("/viewer/assets/"+asset).status_code, 200)
        self.assertEqual(self.c.get("/viewer/assets/main.js").status_code, 404)
        for route in (self.path, self.clip, "/viewer/events/test/clip"):
            self.assertEqual(self.c.get(route).status_code, 401)
        self.login()
        info = self.c.get(self.path).json()
        self.assertEqual(set(info), {"camera_name","reason","created_at","remaining"})
        self.assertEqual(info["camera_name"], "Aisle")
        self.assertTrue(1 <= info["remaining"] <= 900)
        res = self.c.get(self.clip, headers={"Range":"bytes=0-63"})
        self.assertEqual(res.status_code, 206)
        self.assertEqual(res.content, self.media[:64])
        self.assertEqual(res.headers["content-type"], "video/mp4")
        self.assertIn("no-store", res.headers["cache-control"])
        self.assertIn("frame-ancestors 'none'", res.headers["content-security-policy"])
        self.assertEqual(self.c.get(self.clip).content, self.media)
        self.assertEqual(self.c.get("/viewer/events/test/clip").content, self.media)
        self.assertIn(self.key, self.desktop.get("/api/audit").text)
        self.assertEqual(self.desktop.delete("/api/events/"+self.key).status_code, 200)
        self.assertEqual(self.c.get(self.clip).status_code, 404)

    def test_isolation_logout_role_and_expiry(self):
        viewer = {"username":"tester","password":"test reviewer login"}
        self.desktop.post("/api/team", json={**viewer,"role":"reviewer","name":"Reviewer"}).raise_for_status()
        res = self.c.post("/viewer/login", json=viewer)
        self.assertEqual(res.status_code, 401)
        self.assertNotIn(viewer["password"], res.text)
        local = self.desktop.cookies[LOCAL_COOKIE]
        self.assertEqual(self.c.get(self.clip, headers={"Cookie":COOKIE+"="+local}).status_code, 401)
        token = self.login()
        self.assertEqual(self.desktop.get("/api/state", headers={"Cookie":LOCAL_COOKIE+"="+token}).status_code, 401)
        self.assertEqual(self.c.post("/viewer/logout", json={}).status_code, 200)
        self.assertEqual(self.c.get(self.clip, headers={"Cookie":COOKIE+"="+token}).status_code, 401)
        token = self.login()
        with self.storage.open(True) as db:
            db.execute("UPDATE sessions SET expires=? WHERE digest=?", (time.time()-1, token_digest(token)))
        self.assertEqual(self.c.get(self.clip).status_code, 401)
        self.login()
        self.desktop.post("/api/password", json={"current_password":self.owner["password"],
                                                  "password":"changed test password"}).raise_for_status()
        self.assertEqual(self.c.get(self.clip).status_code, 401)

    def test_boundary_denials(self):
        for route in ["/api/setup", "/api/state", "/api/team", "/api/events/"+self.key+"/clip", "/static/main.js"]:
            self.assertEqual(self.c.get(route).status_code, 404)
        for headers in ({"Origin":"https://different.invalid"}, {"X-Aislewatch":""}, {"Origin":""},
                        {"X-Forwarded-Proto":"http"}, {"Host":"127.0.0.1:8765"}, {"Host":"shop.private.test"},
                        {"Sec-Fetch-Site":"cross-site"}):
            response = self.c.post("/viewer/login", json=self.owner, headers=headers)
            self.assertEqual(response.status_code, 403, headers)
        other = TestClient(self.app,base_url=ORIGIN,client=("192.168.1.10",8001),headers=PROXY)
        self.addCleanup(other.close)
        self.assertEqual(other.get("/").status_code, 403)
        self.assertEqual(self.desktop.get("/viewer/events/test/clip").status_code, 404)
