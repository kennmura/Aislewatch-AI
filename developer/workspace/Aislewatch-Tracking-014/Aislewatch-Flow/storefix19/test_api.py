"""Real authentication, local API and SQLite lifecycle. No ports, feeds, or notifications."""
from contextlib import ExitStack
import sqlite3
import time
from unittest import TestCase
from unittest.mock import patch

from edge import db, workers
from storeguard19.before import add
from .before import client, credentials, hold, scratch
from .recovery import build

HEALTH = "/api/storage/cleanup"
RETRY = HEALTH+"/retry"


def event(path):
    return "/api/events/"+path.stem


class RecoveryAPI(TestCase):
    def setUp(self):
        self.home = self.enterContext(scratch())
        self.owner = credentials("owner")
        self.reviewer = credentials("staff")

    def setup(self, c):
        response = c.post("/api/setup", json=dict(self.owner, store="Generated", demo=False))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user"]["role"], "owner")

    def login(self, c, person):
        response = c.post("/api/login", json={k:person[k] for k in ("username","password")})
        self.assertEqual(response.status_code, 200)

    def reporter(self, c):
        response = c.get(HEALTH)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn(str(self.home), response.text)
        result = response.json()
        self.assertFalse(result["delivery"])
        self.assertFalse(result["camera_acquisition"])
        self.assertTrue(result["maintenance_running"])
        self.assertFalse(result["maintenance_error"])
        return result

    def assertPending(self, response, path, committed):
        self.assertEqual(response.status_code, 202)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(response.json()["cleanup"], "pending")
        self.assertEqual(response.json()["change_committed"], committed)
        self.assertNotIn(path.stem, response.text)
        self.assertNotIn(str(self.home), response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def assertGone(self, c, path):
        for suffix in ("", "/clip", "/poster"):
            self.assertEqual(c.get(event(path)+suffix).status_code, 404)
        self.assertNotIn(path.stem, c.get("/api/state").text)

    def test_roles_request_guards_visibility_and_manual_retry(self):
        api = build(self.home, period=60)
        with client(api) as c:
            clip = add(api.state.storage, 1, False)
            keep = add(api.state.storage, 2, False)
            for method, url in (("GET", HEALTH), ("POST", RETRY), ("DELETE", event(clip))):
                self.assertEqual(c.request(method, url).status_code, 401)
            self.setup(c)
            self.assertEqual(c.post("/api/team", json=dict(self.reviewer, role="reviewer")).status_code, 200)
            self.assertEqual(c.post("/api/logout").status_code, 200)
            self.login(c, self.reviewer)
            self.assertEqual(c.get(event(clip)+"/clip", headers={"Range":"bytes=0-4"}).status_code, 206)
            self.assertEqual(c.get(HEALTH).status_code, 403)
            self.assertEqual(c.post(RETRY).status_code, 403)
            self.assertEqual(c.delete(event(clip)).status_code, 403)
            self.assertEqual(c.patch("/api/settings", json={"retention_days":1}).status_code, 403)
            self.assertTrue(clip.exists())
            self.assertEqual(c.post("/api/logout").status_code, 200)
            self.login(c, self.owner)
            self.assertEqual(c.delete(event(clip), headers={"X-Aislewatch":""}).status_code, 403)
            self.assertEqual(c.post(RETRY,headers={"Origin":"https://other.invalid"}).status_code, 403)
            with hold(clip):
                self.assertPending(c.delete(event(clip)), clip, True)
                self.assertGone(c, clip)
                self.assertTrue(clip.exists())
                self.assertFalse(clip.with_suffix(".jpg").exists())
                self.assertEqual(self.reporter(c)["pending_events"], 1)
                self.assertPending(c.post(RETRY), clip, False)
                self.assertEqual(c.delete(event(clip)).status_code, 404)
                self.assertEqual(c.post("/api/logout").status_code, 200)
                self.login(c, self.reviewer)
                self.assertGone(c, clip)
                self.assertEqual(c.get(HEALTH).status_code, 403)
                self.assertEqual(c.post(RETRY).status_code, 403)
                self.assertEqual(c.post("/api/logout").status_code, 200)
                self.login(c, self.owner)
            self.assertEqual(self.reporter(c)["pending_events"], 1)
            self.assertTrue(clip.exists())  # GET is read-only.
            self.assertEqual(c.post(RETRY).json()["cleanup"], "queue_empty")
            self.assertFalse(clip.exists())
            self.assertEqual(c.get(event(keep)+"/clip").content, keep.read_bytes())
            actions = [r["action"] for r in c.get("/api/audit").json()]
            self.assertEqual(actions.count("Deleted event"), 1)
            self.assertEqual(c.delete(event(keep)).json(), {"ok":True})
            self.assertFalse(keep.exists())
        self.assertFalse(api.state.workers.maintenance.is_alive())

    def test_locked_restart_and_automatic_retry(self):
        api = build(self.home, period=60)
        with ExitStack() as reader:
            with client(api) as c:
                self.setup(c)
                clip = add(api.state.storage, 3, False)
                reader.enter_context(hold(clip))
                self.assertPending(c.delete(event(clip)), clip, True)
            reopened = build(self.home, period=.2)
            with client(reopened) as c:
                self.login(c, self.owner)
                self.assertGone(c, clip)
                self.assertEqual(self.reporter(c)["pending_events"], 1)
                self.assertTrue(clip.exists())
                reader.close()
                until = time.monotonic()+8
                while self.reporter(c)["pending_events"] and time.monotonic() < until:
                    time.sleep(.05)
                self.assertEqual(self.reporter(c)["cleanup"], "queue_empty")
                self.assertFalse(clip.exists())
        self.assertFalse(reopened.state.workers.maintenance.is_alive())

    def test_legacy_owner_orphan_recovery_and_untracked_visibility(self):
        # An older app committed its audit record, but failed before file removal.
        from edge import app
        with ExitStack() as reader:
            old = app.create_app(self.home)
            with client(old, errors=False) as c:
                self.setup(c)
                clip = add(old.state.storage, 5, False)
                reader.enter_context(hold(clip))
                self.assertEqual(c.delete(event(clip)).status_code, 500)
                self.assertGone(c, clip)
            unknown = old.state.storage.media/("b"*32+".mp4")
            unknown.write_bytes(b"untracked fixture")
            new = build(self.home, period=60)
            with client(new) as c:
                self.login(c, self.owner)
                status = self.reporter(c)
                self.assertEqual((status["untracked_events"],status["pending_events"]), (1,1))
                self.assertGone(c, clip)
                reader.close()
                self.assertEqual(c.post(RETRY).json()["cleanup"], "inspect")
                self.assertEqual(self.reporter(c)["untracked_events"], 1)
                self.assertFalse(clip.exists())
                self.assertTrue(unknown.exists())
        self.assertIs(app.Storage, db.Storage)
        self.assertIs(app.Supervisor, workers.Supervisor)

    def test_shorter_retention_during_playback(self):
        api = build(self.home, period=60)
        with client(api) as c:
            self.setup(c)
            storage = api.state.storage
            old, active = add(storage, 7, False), add(storage, 8, False)
            with storage.open(True) as con:
                con.execute("UPDATE events SET created_at=? WHERE id=?", (db.stamp(time.time()-172800),old.stem))
            self.assertEqual(c.get("/api/state").json()["total_events"], 2)
            with hold(old):
                self.assertPending(c.patch("/api/settings",json={"retention_days":1}), old, True)
                self.assertGone(c, old)
                state = c.get("/api/state").json()
                self.assertEqual(state["retention_days"], 1)
                self.assertEqual(state["total_events"], 1)
                self.assertEqual(self.reporter(c)["pending_events"], 1)
            self.assertEqual(c.post(RETRY).json()["pending_events"], 0)
            self.assertTrue(active.exists())
            self.assertFalse(old.exists())

    def test_isolation(self):
        with self.assertRaisesRegex(RuntimeError, "rehearsal"):
            build(self.home.parent/"other")
        api = build(self.home)
        with client(api) as c:
            self.assertEqual(c.post("/api/setup",json=dict(self.owner,store="Test",demo=True)).status_code,400)
            self.setup(c)
            self.assertEqual(c.get("/api/state").json()["cameras"], [])
            for url in ("/api/cameras", "/api/upload", "/api/alerts/phone-test"):
                self.assertEqual(c.post(url).status_code, 404)
            self.assertEqual(c.get("/api/alerts/sample").status_code, 404)
            self.assertEqual(c.get("/").status_code, 404)
            self.assertFalse(api.state.workers.phone.configured)
            self.assertIsNone(api.state.workers.phone.worker)
            self.assertFalse(api.state.workers.jobs)

    def test_disabled_camera_record_blocks_rehearsal_startup(self):
        api = build(self.home)
        with client(api):
            with api.state.storage.open(True) as con:
                # Empty source, disabled and offline. No worker can acquire it.
                con.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,live,enabled,status,created_at,updated_at)
                    VALUES('inactive','fixture','', '[0,0,1,1]',50,0,0,'stopped',?,?)""", (db.stamp(),db.stamp()))
        reopened = build(self.home)
        with self.assertRaisesRegex(RuntimeError, "empty camera"):
            with client(reopened):
                self.fail("Camera inventory should prevent startup")
        self.assertFalse(reopened.state.workers.jobs)

    def test_stalled_maintenance_visible_to_owner(self):
        api = build(self.home, period=.2)
        with client(api) as c:
            self.setup(c)
            clip = add(api.state.storage, 24, False)
            with hold(clip), patch.object(api.state.storage, "retry",
                                          side_effect=sqlite3.OperationalError("fixture unavailable")):
                self.assertPending(c.delete(event(clip)), clip, True)
                until = time.monotonic()+6
                status = c.get(HEALTH).json()
                while not status["maintenance_error"] and time.monotonic() < until:
                    time.sleep(.05)
                    status = c.get(HEALTH).json()
                self.assertTrue(status["maintenance_error"])
                self.assertEqual(status["pending_events"], 1)
                self.assertNotIn("fixture unavailable", str(status))
                self.assertGone(c, clip)
            until = time.monotonic()+6
            while c.get(HEALTH).json()["maintenance_error"] and time.monotonic() < until:
                time.sleep(.05)
            self.assertEqual(self.reporter(c)["pending_events"], 0)
            self.assertFalse(clip.exists())

    def test_expiry_during_restart(self):
        first = build(self.home)
        with client(first) as c:
            self.setup(c)
            clip = add(first.state.storage, 21)
            active = add(first.state.storage, 22, False)
        with hold(clip):
            second = build(self.home, period=60)
            with client(second) as c:
                self.login(c, self.owner)
                self.assertGone(c, clip)
                self.assertEqual(self.reporter(c)["pending_events"], 1)
                self.assertTrue(clip.exists())
                self.assertTrue(active.exists())
        final = build(self.home)
        with client(final) as c:
            self.login(c, self.owner)
            self.assertEqual(self.reporter(c)["pending_events"], 0)
            self.assertFalse(clip.exists())
            self.assertTrue(active.exists())
