from unittest import TestCase
from .finalize import replay


class Recover(TestCase):
    def test_baseline(self):
        r=replay("avc",10,8,"normal")
        e,=r["events"]
        self.assertEqual((e["state"],e["stop"],e["frames"]),("short",10.,50))
        self.assertEqual(e["first_end"],9.2)
        self.assertFalse(e["late_update"])

    def test_full_and_quiet(self):
        self.assertFalse(replay("mjpeg",10,None,"normal")["events"])
        e,=replay("hevc",10,3,"normal")["events"]
        self.assertEqual((e["state"],e["stop"]),("saved",8.))

    def test_disconnect_and_write(self):
        for mode in ("error","cancel","replace_failure"):
            with self.subTest(mode=mode):
                e,=replay("ts",10,8,mode)["events"]
                self.assertEqual((e["state"],e["stop"],e["frames"]),("short",9.2,43))
                self.assertFalse(e["late_update"])

    def test_deleted(self):
        self.assertEqual(replay("avc",10,8,"deleted")["events"],[])

    def test_stale_callback(self):
        e,=replay("avc",10,8,"rollover")["events"]
        self.assertEqual((e["state"],e["stop"]),("short",9.2))
        self.assertFalse(e["late_update"])
