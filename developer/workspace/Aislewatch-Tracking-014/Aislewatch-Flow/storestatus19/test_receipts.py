"""Checks against generated directories and the real internal HTTP route only."""
from unittest import TestCase
from unittest.mock import patch

from edge.db import audit
from storefix19.before import scratch, client, credentials, hold
from storeguard19.before import add
from .preview import panel

HISTORY = "/api/storage/history"


class LocalReceipts(TestCase):
    def setUp(self):
        home = self.enterContext(scratch())
        app = panel(home, period=60)
        self.store = app.state.storage
        self.c = self.enterContext(client(app))
        self.assertEqual(self.c.get(HISTORY).status_code, 401)
        self.assertEqual(self.c.post("/api/setup",json=dict(credentials("owner"),store="Test")).status_code,200)

    def history(self):
        reply = self.c.get(HISTORY)
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.headers["cache-control"],"no-store")
        for row in reply.json():
            self.assertEqual(set(row), {"request","requested","state"})
        return [row["state"] for row in reply.json()]

    def test_queue_membership_is_per_recording(self):
        blocked, other = add(self.store,1,False), add(self.store,2,False)
        with hold(blocked):
            self.assertEqual(self.c.delete("/api/events/"+blocked.stem).status_code,202)
            self.assertEqual(self.c.delete("/api/events/"+other.stem).status_code,200)
            self.assertEqual(self.history(), ["absent","pending"])
            self.assertEqual(self.store.pending(),1)
        self.assertEqual(self.history(), ["absent","pending"])
        self.assertTrue(blocked.exists())
        self.assertEqual(self.c.post("/api/storage/cleanup/retry").status_code,200)
        self.assertEqual(self.history(), ["absent","absent"])

    def test_poster_return_and_unreadable_status(self):
        clip = add(self.store,3,False)
        self.assertEqual(self.c.delete("/api/events/"+clip.stem).status_code,200)
        self.assertEqual(self.history(), ["absent"])
        with patch.object(self.store, "_regular",side_effect=PermissionError("fixture")):
            self.assertEqual(self.history(), ["inspect"])
        poster = clip.with_suffix(".jpg")
        poster.write_bytes(b"restored generated marker")
        self.assertEqual(self.store.pending(),0)
        self.assertEqual(self.history(), ["inspect"])
        self.assertTrue(poster.exists())

    def test_malformed_receipt_is_not_a_path(self):
        with self.store.open(True) as con:
            audit(con,"test","Deleted event","../ignored")
        with patch.object(self.store,"_regular",side_effect=AssertionError("path accessed")):
            self.assertEqual(self.history(),["inspect"])

    def test_reappearing_record_needs_review(self):
        clip = add(self.store,4,False)
        self.assertEqual(self.c.delete("/api/events/"+clip.stem).status_code,200)
        self.assertEqual(self.history(),["absent"])
        add(self.store,4,False)
        self.assertEqual(self.history(),["inspect"])
