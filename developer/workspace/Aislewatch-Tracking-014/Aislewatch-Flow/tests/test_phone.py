"""Real SQLite + mock HTTPS transport. No credentials or external connections."""
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx

from edge import journey
from edge.db import Storage, stamp
from edge.phone import Phone


class PhoneTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.store = Storage(home.name)
        self.store.initialize()
        self.requests = []
        self.response = (200, {"status": 1})
        self.env = dict(AISLEWATCH_OWNER_URL="", AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_PUSHOVER_TOKEN="T"*30,
                        AISLEWATCH_PUSHOVER_USER="U"*30, AISLEWATCH_PUSHOVER_DEVICE="Owner_1")

    def make(self, start=True, **override):
        with patch.dict(os.environ, {**self.env, **override}):
            phone = Phone(self.store, transport=httpx.MockTransport(self.reply))
        if start:
            phone.start()
        self.addCleanup(phone.stop)
        return phone

    def reply(self, request):
        self.requests.append((time.monotonic(), request))
        if self.response is None:
            raise httpx.ReadTimeout("private information")
        code, data = self.response
        return httpx.Response(code, json=data)

    def publish(self, phone, key="private-id", live=True, demo=False, rollback=False):
        with self.store.open(True) as db:
            db.execute("""INSERT INTO events
                (id,camera_id,camera_name,kind,reason,created_at,duration,offset,demo)
                VALUES (?, 'secret-camera','private name','shelf_change','private reason',?,1,1,?)""",
                       (key, stamp(), demo))
            phone.queue(db, key, "shelf_change", live)
            if rollback:
                db.rollback()
        phone.wake()

    def test_activation_requires_explicit_opt_in_and_valid_credentials(self):
        for overrides in [dict(AISLEWATCH_PHONE_ENABLED=""), dict(AISLEWATCH_PUSHOVER_USER=""),
                          dict(AISLEWATCH_PUSHOVER_DEVICE="a,b")]:
            phone = self.make(**overrides)
            self.assertFalse(phone.status()["configured"])
            self.assertFalse(phone.test()["accepted"])
            self.publish(phone, rollback=True)
            phone.stop()
        self.assertFalse(self.requests)

    def test_import_demo_and_rollback_never_queue(self):
        phone = self.make()
        self.publish(phone, live=False)
        self.publish(phone, "demo", demo=True)
        self.publish(phone, "rollback", rollback=True)
        self.assertEqual(phone.status()["pending"], 0)
        phone.stop()
        self.assertFalse(self.requests)

    def wait_status(self, phone, latest):
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if phone.status()["latest"] == latest:
                return
            time.sleep(.01)
        self.fail(phone.status())

    def test_live_dispatch_and_burst_spacing(self):
        phone = self.make()
        began = time.monotonic()
        self.publish(phone)
        self.wait_status(phone, "accepted")
        now, request = self.requests[0]
        self.assertLess(now - began, 1)
        print(f"\nSQLite insert start to mock provider request {(now-began)*1000:.1f} ms")
        fields = parse_qs(request.content.decode())
        self.assertEqual(str(request.url), "https://api.pushover.net/1/messages.json")
        self.assertEqual(request.method, "POST")
        self.assertEqual(set(fields), {"token","user","device","title","message","ttl"})
        for forbidden in ("private", "secret-camera", "shelf_change", "theft"):
            self.assertNotIn(forbidden, str(fields).lower())
        self.publish(phone, "two")
        self.publish(phone, "three")
        phone.stop()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(phone.status()["pending"], 2)

    def test_test_message_and_throttle(self):
        phone = self.make()
        self.assertEqual(phone.test(), {"accepted": True, "outcome": "accepted"})
        self.assertIn(b"TEST", self.requests[0][1].content)
        self.assertFalse(phone.test()["accepted"])
        self.assertEqual(len(self.requests), 1)

    def test_rejection_is_safe_and_permanent(self):
        phone = self.make()
        self.response = (400, {"errors": ["private information"]})
        self.publish(phone)
        self.wait_status(phone, "rejected")
        self.assertEqual(phone.status()["pending"], 0)
        self.assertFalse(phone.test()["accepted"])
        result = json.dumps(phone.status())
        for secret in ("private", "U"*30, "T"*30, "Owner_1"):
            self.assertNotIn(secret, result)
        self.assertEqual(len(self.requests), 1)

    def test_retry_restart_coalescing_and_max_attempts(self):
        phone = self.make()
        self.response = None
        self.publish(phone)
        self.wait_status(phone, "retrying")
        phone.stop()
        self.assertEqual(phone.status()["pending"], 1)
        self.assertNotIn("private", json.dumps(phone.status()))
        self.response = (503, {})
        for expected in ("retrying", "failed"):
            with self.store.open(True) as db:
                db.execute("UPDATE phone_state SET next_send=0,latest=NULL")
            phone = self.make()
            self.wait_status(phone, expected)
            phone.stop()
        self.assertEqual(phone.status()["pending"], 0)
        self.assertEqual(len(self.requests), 3)

    def test_only_fresh_unreviewed_rows_sent_after_restart(self):
        phone = self.make()
        phone.stop()
        for key in ("one","two","reviewed","old"):
            self.publish(phone, key)
        with self.store.open(True) as db:
            db.execute("UPDATE events SET status='dismissed' WHERE id='reviewed'")
            db.execute("UPDATE phone_queue SET queued=0 WHERE event_id='old'")
        phone = self.make()
        self.wait_status(phone, "accepted")
        self.assertEqual(phone.status()["pending"], 0)
        self.assertEqual(len(self.requests), 1)

    def test_destination_change_drops_old_queue(self):
        phone = self.make()
        phone.stop()
        self.publish(phone)
        new = self.make(AISLEWATCH_PUSHOVER_USER="N"*30)
        self.assertEqual(new.status()["pending"], 0)
        new.stop()
        self.assertFalse(self.requests)

    def test_linked_retry_and_test_use_exact_event(self):
        linked = dict(AISLEWATCH_OWNER_URL="https://SHOP.local:8443/")
        phone = self.make(**linked)
        self.assertTrue(phone.status()["linked"])
        self.assertEqual(phone.origin, "https://shop.local:8443")
        self.assertTrue(phone.test()["accepted"])
        self.response = (503, {})
        self.publish(phone, key="a"*32)
        self.wait_status(phone, "retrying")
        phone.stop()
        with self.store.open(True) as db:
            self.assertGreater(db.execute("SELECT next_send FROM phone_state").fetchone()[0], time.time()+4)
            db.execute("UPDATE phone_state SET next_send=0")
        self.response = (200, {"status": 1})
        phone = self.make(**linked)
        self.wait_status(phone, "accepted")
        self.assertEqual(len(self.requests), 3)
        for (_, request), key in zip(self.requests, ("test", "a"*32, "a"*32)):
            fields = parse_qs(request.content.decode())
            self.assertEqual(fields["url"], [f"https://shop.local:8443/#event={key}"])
            self.assertNotIn("secret-camera", str(fields))
            self.assertNotIn("private reason", str(fields))

    def test_origin_safety(self):
        good = self.make(AISLEWATCH_OWNER_URL="https://EXAMPLE.com:443/")
        self.assertEqual(good.origin, "https://example.com")
        good.stop()
        for origin in ("https://localhost", "https://127.0.0.1", "https://[::1]",
                       "https://0x7f000001", "https://[::ffff:127.0.0.1]", "https://127.1",
                       "http://a", "https://u:a@b", "https://a/?b", "https://a/#c",
                       "https://a/clip", "https://a:0", "https://a:99999", "https://a@b"):
            phone = self.make(AISLEWATCH_OWNER_URL=origin)
            self.assertEqual(phone.origin, "")
            self.assertFalse(phone.status()["configured"])
            self.assertFalse(phone.test()["accepted"])
        self.assertFalse(self.requests)

    def test_quota_and_non_success_responses(self):
        for code, body, expected in ((429, {}, "quota"), (200, {"status":0}, "rejected"),
                                     (302, {}, "unavailable")):
            phone = self.make(AISLEWATCH_PUSHOVER_DEVICE=str(code))
            self.response = (code, body)
            self.assertEqual(phone.test(), {"accepted": False, "outcome": expected})
            self.assertFalse(phone.test()["accepted"])
            phone.stop()
        self.assertEqual(len(self.requests), 3)

    def staged(self, phone, key, kind="item_removed", live=True):
        with self.store.open(True) as db:
            when = stamp()
            db.execute("""INSERT INTO events
                (id,camera_id,camera_name,kind,reason,created_at,duration,offset)
                VALUES (?, 'secret-camera','private name',?,'private reason',?,8,3)""",
                       (key,kind,when))
            journey.start(db,key,kind,live,when)
            data = journey.describe(db,key)
            phone.queue(db,key,kind,live,priority=data["priority"])

    def advance(self, phone, key, action, **fields):
        with self.store.open(True) as db:
            revision = journey.describe(db,key)["revision"]
            data = journey.change(db,key,action,"staff",revision,**fields)
            if data["alert"]:
                phone.queue(db,key,"item_removed",True,priority=data["priority"])

    def test_elevations_after_delivery_are_distinct_and_idempotent(self):
        phone = self.make(AISLEWATCH_OWNER_URL="https://review.invalid")
        phone.stop()
        key = "b"*32
        self.staged(phone,key)
        phone._dispatch()
        self.advance(phone,key,"bag")
        phone._dispatch()
        self.advance(phone,key,"bind",sku="APPLE",item_ref="cart1:unit1")
        with self.store.open(True) as db:
            phone.queue(db,key,"item_removed",True,priority="immediate")
        self.assertEqual(phone.status()["pending"],0)
        self.advance(phone,key,"exit")
        phone._dispatch()
        with self.store.open(True) as db:
            phone.queue(db,key,"item_removed",True,priority="high")
        phone._dispatch()
        self.assertEqual(len(self.requests),3)
        for i,text in enumerate(["New activity","Immediate review","High priority"]):
            fields = parse_qs(self.requests[i][1].content.decode())
            self.assertNotIn("priority",fields)  # OS quiet hours still apply.
            self.assertNotIn("private",str(fields))
            self.assertNotIn("APPLE",str(fields))
            self.assertIn(text,fields["message"][0])
            self.assertEqual(fields["url"],[f"https://review.invalid/#event={key}"])

    def test_queued_escalation_replaces_old_and_survives_inflight_completion(self):
        phone = self.make()
        phone.stop()
        key = "b"*32
        self.staged(phone,key)
        self.staged(phone,"a"*32)
        self.advance(phone,key,"clothing")

        def receive(req):
            self.advance(phone,key,"exit")
            return self.reply(req)

        phone.transport = httpx.MockTransport(receive)
        phone._dispatch()
        self.assertEqual(phone.status()["pending"],2)
        phone.transport = httpx.MockTransport(self.reply)
        phone._dispatch()
        self.assertEqual(phone.status()["pending"],1)
        self.assertEqual(len(self.requests),2)
        messages = [parse_qs(req.content.decode())["message"][0] for _,req in self.requests]
        self.assertIn("Immediate review",messages[0])
        self.assertIn("High priority",messages[1])

    def test_superseded_resolved_imported_and_deleted_suppression(self):
        phone = self.make()
        phone.stop()
        for name in ("dismissed","flagged","uncertain","deleted","paid","returned","reopen","checkout"):
            self.staged(phone,name)
            self.advance(phone,name,"exit" if name!="checkout" else "bag")
            if name in ("paid","returned","reopen","checkout"):
                self.advance(phone,name,name)
            else:
                with self.store.open(True) as db:
                    if name=="deleted":
                        db.execute("DELETE FROM events WHERE id=?", (name,))
                    else:
                        db.execute("UPDATE events SET status=? WHERE id=?", (name,name))
        self.staged(phone,"import","hand_to_body",live=False)
        with self.store.open(True) as db:
            phone.queue(db,"import","hand_to_body",True,priority="immediate")
        self.assertEqual(phone.status()["pending"],0)
        phone._dispatch()
        self.assertFalse(self.requests)

    def test_urgent_alert_respects_provider_backoff_and_expiration(self):
        phone = self.make()
        phone.stop()
        self.response = (429, {})
        self.staged(phone,"normal")
        phone._dispatch()
        self.staged(phone,"urgent","hand_to_bag")
        phone._dispatch()
        self.assertEqual(len(self.requests),1)
        self.assertEqual(phone.status()["pending"],1)
        with self.store.open(True) as db:
            db.execute("UPDATE events SET created_at=? WHERE id='urgent'",(stamp(time.time()-91*86400),))
            db.execute("UPDATE phone_state SET next_send=0")
        phone._dispatch()
        self.assertEqual(phone.status()["pending"],0)
        self.assertEqual(len(self.requests),1)
