"""No real network, model downloads or third-party binaries required."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from edge import setup_models as sm


class ModelSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "models"
        self.body = {"pose.task":b"test pose bytes", "objects.tflite":b"test object bytes"}
        models = tuple(sm.Model(name,"https://storage.googleapis.com/"+name,len(body),
                              hashlib.sha256(body).hexdigest()) for name,body in self.body.items())
        override=patch.object(sm, "MODELS", models)
        override.start()
        self.addCleanup(override.stop)
        self.requests = []
        self.reply = lambda name: httpx.Response(200, content=self.body[name])
        self.transport = httpx.MockTransport(self.fetch)

    def fetch(self, request):
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.url.scheme, "https")
        self.assertEqual(request.url.host, "storage.googleapis.com")
        self.assertNotIn("Authorization", request.headers)
        name=request.url.path[1:]
        self.requests.append(name)
        return self.reply(name)

    def install(self):
        return sm.install(self.base, transport=self.transport)

    def test_install_then_offline_verify_and_repeat(self):
        self.assertEqual(self.install(),2)
        self.assertEqual(self.requests, list(self.body))
        self.assertEqual(self.install(),0)
        with patch.object(httpx,"Client",side_effect=AssertionError("Network disabled")):
            sm.verify(self.base)
            with patch.dict(os.environ, {"AISLEWATCH_FLOW_MODELS":str(self.base)}):
                self.assertEqual(sm.main(["--verify-only"]), 0)
        self.assertEqual(self.requests, list(self.body))
        for name,data in self.body.items():
            self.assertEqual((self.base/name).read_bytes(),data)

    def test_recheck_detects_same_length_corruption_without_overwrite(self):
        self.install()
        pose=self.base/"pose.task"
        damaged=b"X"*len(self.body["pose.task"])
        pose.write_bytes(damaged)
        with self.assertRaises(sm.InstallError):
            sm.verify(self.base)
        with self.assertRaises(sm.InstallError):
            self.install()
        self.assertEqual(pose.read_bytes(),damaged)
        self.assertEqual(len(self.requests),2)

    def test_bad_response_never_publishes_incomplete_pair(self):
        for response in (httpx.Response(302,headers={"Location":"https://other.invalid/"}),
                         httpx.Response(502),httpx.Response(200,content=b"short"),
                         httpx.Response(200,content=b"X"*len(self.body['objects.tflite'])),
                         httpx.Response(200,content=b"X"*100)):
            self.reply=lambda name: response if name=="objects.tflite" else httpx.Response(200,content=self.body[name])
            with self.subTest(status=response.status_code):
                with self.assertRaises(sm.InstallError):
                    self.install()
                self.assertEqual(list(self.base.iterdir()),[])

    def test_missing_does_not_fetch_in_check_mode_or_create_files(self):
        with self.assertRaises(sm.InstallError):
            sm.verify(self.base)
        self.assertFalse(self.base.exists())
        self.assertFalse(self.requests)

    def test_refuse_path_into_application(self):
        with self.assertRaises(sm.InstallError):
            sm.install(Path(__file__).resolve().parents[1]/'web',transport=self.transport)
        self.assertFalse(self.requests)

    def test_reject_symlink(self):
        self.base.mkdir()
        src=self.base.parent/"other"
        src.write_bytes(self.body["pose.task"])
        try:
            (self.base/"pose.task").symlink_to(src)
        except OSError:
            self.skipTest("Filesystem lacks symlink support")
        with self.assertRaises(sm.InstallError):
            self.install()
        self.assertFalse(self.requests)
