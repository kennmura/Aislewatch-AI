"""Store-level regressions across marker observations, settlement and phone delivery."""
import os
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import httpx

from edge import flow, journey
from edge.db import Storage, stamp, uid
from edge.phone import Phone


class FlowRegression(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.store = Storage(home.name)
        self.store.initialize()
        with self.store.open(True) as db:
            flow.migrate(db)
        with patch.dict(os.environ, AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_OWNER_URL="",
                        AISLEWATCH_PUSHOVER_TOKEN="T"*30, AISLEWATCH_PUSHOVER_USER="U"*30,
                        AISLEWATCH_PUSHOVER_DEVICE=""):
            self.phone = Phone(self.store,transport=httpx.MockTransport(self.fail))
        self.phone.start()
        self.phone.stop()  # Drive the persistent queue without touching a provider.
        self.workers = SimpleNamespace(phone=self.phone)

    def observe(self, kind, tag=9):
        eid = uid()
        now = stamp()
        with self.store.open(True) as db:
            db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,
                        duration,offset,tag_id) VALUES (?,?,?,?,?,?,8,3,?)""",
                       (eid,uid(),"Unit test",kind,"Check",now,tag))
            result = flow.record(db,eid,dict(kind=kind,tag_id=tag),True,now)
            if result and result.get("alert"):
                flow.message(db,self.workers,result)
        return eid,result

    def create_bound_event(self):
        eid,_ = self.observe("item_removed")
        with self.store.open(True) as db:
            journey.change(db,eid,"bind","owner",0,sku="sku1",item_ref="cart1:unit9")
        return eid

    def settle(self,action):
        with self.store.open(True) as db:
            result = journey.pos(db,action,"register",sku="sku1",item_ref="cart1:unit9",line_id="A-9")
            if result["alert"]:
                flow.message(db,self.workers,result)
            return result

    def test_paid_return_then_void_never_reactivates_old_exit(self):
        self.create_bound_event()
        self.observe("exit_crossing")
        self.assertEqual(self.phone.status()["pending"],1)
        self.settle("paid")
        self.observe("item_returned")
        reversal = self.settle("void")
        self.assertEqual(reversal["closed_reason"],"returned")
        self.assertFalse(reversal["exit_seen"])
        self.assertFalse(reversal["alert"])
        self.assertEqual(self.phone.status()["pending"],0)

    def test_paid_exit_silent_until_verified_line_voided(self):
        self.create_bound_event()
        self.settle("paid")
        _,paid = self.observe("exit_crossing")
        self.assertEqual(paid["stage"],"closed")
        self.assertTrue(paid["exit_seen"])
        self.assertEqual(self.phone.status()["pending"],0)
        reversal = self.settle("void")
        self.assertEqual(reversal["stage"],"exit_review")
        self.assertTrue(reversal["alert"])
        self.assertEqual(self.phone.status()["pending"],1)
        self.assertFalse(self.settle("void")["alert"])

    def test_returned_unit_can_be_removed_again(self):
        self.observe("item_removed")
        self.observe("item_returned")
        newest,_ = self.observe("item_removed")
        _,exit_review = self.observe("exit_crossing")
        self.assertIsNotNone(exit_review)
        self.assertEqual(exit_review["event_id"],newest)
        self.assertEqual(exit_review["priority"],"high")

    def test_unresolved_duplicate_still_abstains(self):
        self.observe("item_removed")
        self.observe("item_removed")
        self.assertIsNone(self.observe("exit_crossing")[1])
        self.assertEqual(self.phone.status()["pending"],0)

    def test_conflicting_serials_cannot_become_alternate_views(self):
        first,_ = self.observe("item_removed",3)
        second,_ = self.observe("item_removed",4)
        with self.assertRaises(journey.JourneyError):
            with self.store.open(True) as db:
                journey.change(db,first,"link","owner",0,other_id=second)

    def test_pos_requires_unambiguous_nonbrowser_credentials(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        token = "T"*32
        api = FastAPI()
        with patch.dict(os.environ, AISLEWATCH_POS_TOKEN=token):
            flow.register(api,self.store,self.workers,lambda: {})
        self.create_bound_event()
        body = dict(action="paid",sku="sku1",item_ref="cart1:unit9",line_id="A-9")
        auth = ("Authorization","Bearer "+token)
        with TestClient(api) as client:
            for headers in ([], [auth,auth], [auth,("Cookie","")], [auth,("Origin","")]):
                self.assertEqual(client.post("/api/pos",json=body,headers=headers).status_code,403)
            result = client.post("/api/pos",json=body,headers=[auth]).raise_for_status().json()
            self.assertFalse(result["replayed"])
            self.assertEqual(result["stage"],"closed")
