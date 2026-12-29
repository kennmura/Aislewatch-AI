"""Alert routing and access. All HTTP requests stay in this process."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
from fastapi.testclient import TestClient

from edge.app import create_app
from edge.alerts import AlertHub
from edge.db import ROOT, uid
from edge.phone import Phone


class AlertAPI(unittest.TestCase):
    def test_only_owners_can_send_and_check_phone(self):
        settings = dict(AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_PUSHOVER_TOKEN="T"*30,
                        AISLEWATCH_PUSHOVER_USER="U"*30, AISLEWATCH_OWNER_URL="https://review.invalid",
                        AISLEWATCH_PUSHOVER_DEVICE="")
        calls = []

        def answer(req):
            calls.append(parse_qs(req.content.decode()))
            return httpx.Response(200, json={"status": 1})

        with TemporaryDirectory() as tmp, patch.dict(os.environ, settings):
            for key in list(os.environ):
                if key.startswith("AISLEWATCH_") and key not in settings:
                    del os.environ[key]
            with patch('edge.workers.Phone', lambda db: Phone(db, transport=httpx.MockTransport(answer))):
                app = create_app(Path(tmp))
            url = "http://127.0.0.1:8765"
            with TestClient(app, base_url=url, headers={"X-Aislewatch":"1", "Origin":url}) as c:
                endpoint = "/api/alerts/phone-test"
                self.assertEqual(c.post(endpoint).status_code, 401)
                self.assertEqual(c.get("/api/alerts").status_code, 401)
                self.assertEqual(c.get("/api/alerts/sample").status_code, 401)
                c.post("/api/setup", json=dict(username="owner", name="Owner", store="Staged",
                       password="synthetic owner 00", demo=True)).raise_for_status()
                detail = c.get("/api/alerts/status").json()
                self.assertEqual(detail["pending"], 0)
                self.assertTrue(detail["linked"])
                self.assertNotIn("T"*30, str(detail))
                self.assertEqual(c.get("/api/alerts/sample").content, (ROOT/"samples/shelf-test.mp4").read_bytes())
                self.assertEqual(c.post(endpoint, headers={"Origin":"https://bad.invalid"}).status_code, 403)
                self.assertFalse(calls)
                self.assertTrue(c.post(endpoint).json()["accepted"])
                self.assertEqual(calls[0]["url"], ["https://review.invalid/#event=test"])
                self.assertIn("TEST", calls[0]["message"][0])
                self.assertFalse(c.post(endpoint).json()["accepted"])
                self.assertEqual(c.get("/api/alerts/status").json()["latest"], "accepted")
                reviewer = {"username":"helper","password":"synthetic helper 00"}
                c.post("/api/team", json=dict(**reviewer, name="Helper", role="reviewer")).raise_for_status()
                c.post("/api/logout").raise_for_status()
                c.post("/api/login", json=reviewer).raise_for_status()
                self.assertEqual(c.post(endpoint).status_code, 403)
                self.assertEqual(c.get("/api/alerts/status").status_code, 403)
                self.assertEqual(c.get("/api/alerts").status_code, 403)
                self.assertEqual(len(calls), 1)


class LiveEvents(unittest.IsolatedAsyncioTestCase):
    async def test_revoke_session_before_delivery(self):
        hub = AlertHub()
        user = {"id":"owner-id","role":"owner"}
        session = dict(user)
        stream = hub.subscribe(None, user, lambda _: session)
        self.assertIn("event: ready", await anext(stream))
        clip = {"id":uid(), "live":True, "kind":"shelf_change"}
        await asyncio.to_thread(hub.emit, clip)
        event = await asyncio.wait_for(anext(stream), 1)
        self.assertEqual(json.loads(event.partition("data: ")[2]), clip)
        session.clear()
        await asyncio.to_thread(hub.emit, clip)
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), 1)
        self.assertFalse(hub._readers)

    async def test_slow_reader_reconnects(self):
        hub = AlertHub()
        owner = dict(id="owner",role="owner")
        stream = hub.subscribe(None, owner, lambda _: owner)
        await anext(stream)
        for _ in range(70):
            hub.emit(dict(id=uid()))
        await asyncio.sleep(0)
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), 1)
        self.assertFalse(hub._readers)


class PhoneLauncher(unittest.TestCase):
    def test_interactive_credentials_never_persist(self):
        import run
        with patch.dict(os.environ, {}), patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", side_effect=["https://review.invalid","phone"]), \
                patch("getpass.getpass", side_effect=["A"*30,"B"*30]), patch("builtins.print") as out:
            os.environ.pop("AISLEWATCH_PUSHOVER_TOKEN", None)
            os.environ["AISLEWATCH_PUSHOVER_USER"] = "original"
            app = run.phone_app()
            phone = app.state.workers.phone
            self.assertTrue(phone.configured)
            self.assertEqual(phone.origin,"https://review.invalid")
            self.assertFalse(phone.worker)
            self.assertNotIn("A"*30, str(out.call_args_list))
            self.assertNotIn("B"*30, str(out.call_args_list))
            self.assertNotIn("AISLEWATCH_PUSHOVER_TOKEN",os.environ)
            self.assertEqual(os.environ["AISLEWATCH_PUSHOVER_USER"], "original")
