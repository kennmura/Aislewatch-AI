"""Time a 1x synthetic shelf change through a real owner HTTP connection.

Run with python -m unittest discover -s tests -p test_owner_timing.py -v.
This measures receipt of the event stream, not a rendered notification or
human acknowledgement. No camera, owner credentials or public services needed.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import uvicorn

from fastapi.testclient import TestClient
from edge.app import create_app
from edge.db import stamp, uid
from edge.phone import Phone

if __package__:
    from .test_vision_rtsp import nals, serve
else:
    from test_vision_rtsp import nals, serve


def messages(stream):
    """Timestamp the SSE dispatch boundary as soon as the client reads it."""
    deadline = time.monotonic() + 12
    event, data = "", []
    for line in stream.iter_lines():
        if time.monotonic() > deadline:
            raise AssertionError("No timely alert received")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line:
            if event:
                yield event, time.perf_counter(), time.time(), "\n".join(data)
            event, data = "", []


def loopback_camera(storage, listener):
    # The public camera configuration API intentionally rejects localhost.
    # Seed a paused camera only in this test's disposable database.
    uri = f"rtsp://127.0.0.1:{listener.getsockname()[1]}/feed"
    cid, now = uid(), stamp()
    with storage.open(True) as db:
        db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,
                      focus,live,enabled,status,created_at,updated_at)
                      VALUES(?, 'Test shelf', 'Loopback', ?, '[0,0,1,1]', 50,
                             'changes', 1, 0, 'paused', ?, ?)""",
                   (cid, storage.cipher.encrypt(uri.encode()), now, now))
    return cid


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class OwnerTiming(unittest.TestCase):
    @patch.dict(os.environ, {})
    def test_live_shelf_to_owner(self):
        for key in list(os.environ):
            if key.startswith("AISLEWATCH_"):
                del os.environ[key]
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as http:
            http.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{http.getsockname()[1]}"
            self.requests = []

            def provider(request):
                self.requests.append((time.perf_counter(), time.time(), request))
                return httpx.Response(200, json={"status": 1})

            # Construct the real phone outbox with an in-memory provider.
            # Fake settings exist only during construction. No network fallback.
            transport = httpx.MockTransport(provider)
            settings = dict(AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_PUSHOVER_TOKEN="T"*30,
                            AISLEWATCH_PUSHOVER_USER="U"*30,
                            AISLEWATCH_OWNER_URL="https://review.invalid")
            with patch("edge.workers.Phone", lambda db: Phone(db, transport=transport)), \
                    patch.dict(os.environ, settings):
                app = create_app(Path(tmp))
            self.assertIs(app.state.workers.phone.transport, transport)
            server = uvicorn.Server(uvicorn.Config(app, log_level="error",
                                    access_log=False, proxy_headers=False, ws="none"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [http]}, daemon=True)
            thread.start()
            try:
                for _ in range(120):
                    if server.started:
                        break
                    time.sleep(.05)
                self.assertTrue(server.started)
                with httpx.Client(base_url=url, trust_env=False, timeout=12,
                                  headers={"X-Aislewatch": "1", "Origin": url}) as client:
                    setup = dict(name="Test owner", username="owner", store="Test",
                                 password=secrets.token_urlsafe(20), demo=False)
                    owner = client.post("/api/setup", json=setup).raise_for_status().json()
                    self.assertEqual(owner["user"]["role"], "owner")
                    self.replay(client, app.state.storage)
                    # Retire the desktop session. The viewer must authenticate
                    # independently and serve the very same detector output.
                    client.post("/api/logout").raise_for_status()
                    linked = parse_qs(self.requests[0][2].content.decode())["url"][0]
                    origin, event_id = linked.split("/#event=")
                    viewing = "/viewer/events/" + event_id
                    phone = TestClient(app, base_url=origin, client=("127.0.0.1", 50001),
                        headers={"X-Forwarded-Proto":"https", "Origin":origin, "X-Aislewatch":"1"})
                    try:
                        self.assertEqual(phone.get(viewing+"/clip").status_code, 401)
                        phone.post("/viewer/login", json={k:setup[k] for k in ("username","password")}).raise_for_status()
                        self.assertEqual(phone.get(viewing).json()["camera_name"], "Test shelf")
                        data = phone.get(viewing+"/clip").raise_for_status()
                        self.assertEqual(data.content, self.evidence)
                        self.assertEqual(data.headers["content-type"], "video/mp4")
                        phone.post("/viewer/logout", json={}).raise_for_status()
                        self.assertEqual(phone.get(viewing+"/clip").status_code, 401)
                        print("Verified identical clip in private viewer, denied before sign-in and after sign-out.")
                    finally:
                        phone.close()
            finally:
                server.should_exit = True
                thread.join(18)
                self.assertFalse(thread.is_alive())

    @patch.dict(os.environ, {})
    def test_closed_desktop_still_queues_private_video(self):
        """Run the live path with no dashboard, open stream or active login."""
        for key in list(os.environ):
            if key.startswith("AISLEWATCH_"):
                del os.environ[key]
        os.environ.update(AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_PUSHOVER_TOKEN="T"*30,
                          AISLEWATCH_PUSHOVER_USER="U"*30, AISLEWATCH_OWNER_URL="https://review.invalid")
        pushed = threading.Event()
        result = []
        def provider(req):
            result.append(parse_qs(req.content.decode())["url"][0])
            pushed.set()
            return httpx.Response(200, json={"status": 1})
        transport = httpx.MockTransport(provider)
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
            with patch("edge.workers.Phone", lambda db: Phone(db, transport=transport)):
                app = create_app(tmp)
            listener.bind(("127.0.0.1", 0))
            listener.settimeout(6)
            listener.listen(1)
            url = "http://127.0.0.1:8765"
            with TestClient(app,base_url=url,headers={"X-Aislewatch":"1","Origin":url}) as client:
                client.post("/api/setup", json=dict(name="Test owner", username="owner", store="Test",
                            password=secrets.token_urlsafe(20), demo=False)).raise_for_status()
                client.post("/api/logout").raise_for_status()
                storage = app.state.storage
                camera = loopback_camera(storage, listener)
                with storage.open(True) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM sessions").fetchone()[0], 0)
                    db.execute("UPDATE cameras SET enabled=1 WHERE id=?", (camera,))
                    row = db.execute("SELECT * FROM cameras WHERE id=?", (camera,)).fetchone()
                feed = threading.Thread(target=serve, args=(listener, nals()), daemon=True)
                feed.start()
                app.state.workers.launch(row)
                try:
                    self.assertTrue(pushed.wait(6))
                    with storage.open() as db:
                        events = db.execute("SELECT id FROM events").fetchall()
                    self.assertEqual(len(events), 1)
                    self.assertEqual(result, ["https://review.invalid/#event="+events[0][0]])
                    self.assertTrue((storage.media/(events[0][0]+".mp4")).is_file())
                finally:
                    feed.join(6)
                    app.state.workers.stop(camera)
                    self.assertFalse(feed.is_alive())

    def replay(self, client, storage):
        # tools/make_fixture.py removes the first product at PTS 3.000 s.
        # The sixth disappears at the first frame >= 4.15 s (frame 63, 4.2 s).
        # Pace access units, not individual NALs, measuring actual send times.
        sent, utc = [], []

        def pace(index):
            if sent:
                time.sleep(max(0, sent[0] + index / 15 - time.perf_counter()))
            sent.append(time.perf_counter())
            utc.append(time.time())

        units = nals()
        self.assertEqual(sum((nal[0] & 31) == 9 for nal in units), 120)
        with socket.socket() as listener, client.stream("GET", "/api/alerts") as stream:
            stream.raise_for_status()
            self.assertTrue(stream.headers["content-type"].startswith("text/event-stream"))
            inbox = messages(stream)
            self.assertEqual(next(inbox)[0], "ready")
            listener.bind(("127.0.0.1", 0))
            listener.settimeout(6)
            listener.listen(1)
            camera = loopback_camera(storage, listener)
            feed = threading.Thread(target=serve, args=(listener, units, pace), daemon=True)
            feed.start()
            try:
                client.post(f"/api/cameras/{camera}/start").raise_for_status()
                name, received, wall, payload = next(inbox)
                self.assertEqual(name, "alert")
                alert = json.loads(payload)
                self.assertTrue(alert["live"])
                self.assertEqual(alert["kind"], "shelf_change")
                clip = client.get(f"/api/events/{alert['id']}/clip")
                clip.raise_for_status()
                with httpx.Client(trust_env=False) as anonymous:
                    self.assertEqual(anonymous.get(clip.url).status_code, 401)
                subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", "pipe:0",
                                "-map", "0:v:0", "-f", "null", "-"],
                               input=clip.content, check=True, timeout=10)
            finally:
                feed.join(12)
                self.assertFalse(feed.is_alive())

        self.assertEqual(len(sent), 120)
        self.assertAlmostEqual(sent[45] - sent[0], 3, delta=.1)
        client.post(f"/api/cameras/{camera}/stop").raise_for_status()
        events = client.get("/api/state").raise_for_status().json()["events"]
        self.assertEqual([row["id"] for row in events], [alert["id"]])
        self.assertEqual(events[0]["camera_id"], camera)
        self.assertEqual(events[0]["created_at"], alert["created_at"])
        created = datetime.fromisoformat(alert["created_at"].replace("Z", "+00:00"))
        self.assertAlmostEqual(sent[63] - sent[0], 4.2, delta=.1)
        latency = received - sent[45]
        after_last = received - sent[63]
        delivery = wall - created.timestamp()
        def clock(epoch):
            return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="microseconds")

        self.assertEqual(len(self.requests), 1)
        when, pushed, request = self.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url), "https://api.pushover.net/1/messages.json")
        self.assertEqual(request.headers["content-type"], "application/x-www-form-urlencoded")
        fields = parse_qs(request.content.decode())
        self.assertEqual(set(fields), {"token", "user", "ttl", "title", "message", "url", "url_title"})
        self.assertEqual(fields["url"], [f"https://review.invalid/#event={alert['id']}"])
        self.assertLess(len(request.content), 1024)
        self.assertNotIn("Test shelf", str(fields))
        self.assertNotIn("theft", str(fields).lower())
        push_delay = pushed - created.timestamp()
        self.evidence = clip.content
        self.measurements = (latency, after_last, delivery, when - sent[45],
                             when - sent[63], push_delay)
        print(f"Source start {clock(utc[0])} / first {clock(utc[45])} / last {clock(utc[63])}")
        print(f"Event {alert['created_at']} / owner SSE {clock(wall)} / final frame {clock(utc[-1])}")
        print(f"Owner SSE: first removal {latency*1000:.1f} ms, "
              f"last removal {after_last*1000:.1f} ms, "
              f"event timestamp {delivery*1000:.1f} ms", flush=True)
        print(f"Mock push request {clock(pushed)} / first removal {(when-sent[45])*1000:.1f} ms, "
              f"last removal {(when-sent[63])*1000:.1f} ms, event timestamp {push_delay*1000:.1f} ms",
              flush=True)
        self.assertGreaterEqual(push_delay, 0)
        self.assertLess(push_delay, 1)
        self.assertLess(when, sent[-1])
        self.assertLess(when - sent[45], 5)
        self.assertGreater(latency, 0)
        self.assertLess(received, sent[-1], "Alert must arrive before EOF")
        self.assertLess(latency, 5)
        self.assertGreaterEqual(delivery, 0)
        self.assertLess(delivery, 1)
