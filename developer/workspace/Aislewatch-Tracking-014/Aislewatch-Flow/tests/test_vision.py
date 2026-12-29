from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from edge import vision as v
from tools.make_fixture import generate

FIXTURE = Path(__file__).resolve().parents[1] / "samples" / "shelf-test.mp4"
ALL = [0, 0, 1, 1]


class FeatureTests(unittest.TestCase):
    def test_one_scene_crossing(self):
        detector = v.Detector(ALL, 50)
        events = []
        for i in range(40):
            frame = np.full((90, 160, 3), 50, np.float32)
            if 8 <= i < 17:
                x = 10+(i-8)*15
                frame[30:55, x:x+14] += 100
            e = detector.step(frame, i)
            if e:
                events.append(e)
        self.assertEqual([e["kind"] for e in events], ["rapid_activity"])

    def test_global_exposure_not_motion(self):
        detector = v.Detector(ALL, 80)
        for i in range(40):
            frame = np.full((90,160,3), 65 + i%3*40, np.float32)
            self.assertIsNone(detector.step(frame, i))

    def test_invalid_input_rejected(self):
        for zone in ([0,0,-1,1], [0,0,1.2,.8], [0,0,0,.2], [0,0,.3]):
            with self.assertRaises(v.VisionError):
                v.Detector(zone, 20)
        with self.assertRaises(v.VisionError):
            v._cmd("http://invalid.example/feed", True)
        with self.assertRaises(v.VisionError):
            v._cmd("rtsp://invalid.example/feed", False)

    def test_models_need_representative_labels(self):
        low = {k: 0.1 for k in v.FIELDS}
        high = {k: 0.9 for k in v.FIELDS}
        self.assertIsNone(v.train([(low, 0)]*20))
        self.assertIsNone(v.train([(low, 0)]*18+[(high, 1)]*2))
        self.assertIsNone(v.train([(low, 0)]*9+[(high, 1)]*10))
        model = v.train([(low, 0)]*10+[(high, 1)]*10+[({}, 1)])
        model = json.loads(json.dumps(model))
        self.assertEqual(model["n"], 20)
        self.assertGreater(v.priority(high, model), v.priority(low, model))
        self.assertIsNone(v.priority({}, model))
        self.assertIsNone(v.priority(high, None))

    def test_live_secrets_stay_out_of_argv(self):
        stream = "rtsp://user:sample-secret@192.168.1.52/stream"
        self.assertNotIn("sample-secret", repr(v._cmd(stream, True)))
        for invalid in ["'", chr(92), chr(0), chr(13), chr(10), " "]:
            with self.assertRaises(v.VisionError):
                v._cmd(stream + invalid, True)

    def test_no_secret_in_child_environment(self):
        with patch.dict(os.environ, {"FFREPORT": "file=secret.log", "APP_SECRET": "test"}):
            self.assertNotIn("FFREPORT", v._env())
            self.assertNotIn("APP_SECRET", v._env())


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
@patch.dict(os.environ, AISLEWATCH_POSE_MODEL="")
class VideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.images, self.events, self.status = [], [], []
        self.stop = threading.Event()

    def process(self, source=FIXTURE, zone=ALL, frame=None, sink=None):
        v.run(str(source), False, zone, 50, self.work, self.stop,
              frame or self.images.append, sink or self.events.append,
              self.status.append)

    def test_end_to_end(self):
        self.process()
        self.assertEqual(self.status, ["processing"])
        self.assertEqual(len(self.events), 1)
        event = self.events[0]
        self.assertEqual(event["kind"], "shelf_change")
        self.assertTrue(2 <= event["offset"] <= 4.4)
        self.assertLessEqual(event["duration"], 8.6)
        self.assertGreater(event["offset"] - event["clip_start"], 1)
        self.assertGreater(event["duration"] - event["offset"], 1)
        self.assertGreater(len(self.images), 3)
        for jpeg in (self.images[0], event["poster"].read_bytes()):
            with Image.open(BytesIO(jpeg)) as im:
                self.assertEqual(im.size, (v.W,v.H))
                im.verify()
        # Verify the actual rendered file decodes completely.
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(event["clip"]),
                        "-f", "null", "-"], check=True)
        if shutil.which("ffprobe"):
            streams = subprocess.check_output(["ffprobe", "-v", "error",
                "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(event["clip"])])
            self.assertEqual(streams.strip(), b"h264")

    def test_inactive_shelf_and_exclusion(self):
        still = self.work / "static.mp4"
        generate(still, active=False)
        self.process(still)
        self.process(zone=[0,0,1,.33])
        self.assertFalse(self.events)

    def test_cancellation(self):
        self.process(frame=lambda _: self.stop.set())
        self.assertFalse(self.events)
        self.assertFalse(list(self.work.iterdir()))

    def test_invalid_file_safe_error(self):
        path = self.work / "redacted.mp4"
        path.write_bytes(b"not a video")
        with self.assertRaises(v.VisionError) as cm:
            self.process(path)
        self.assertNotIn("redacted", str(cm.exception))

    def test_failed_sink_removes_clip_and_poster(self):
        def bad_sink(event):
            raise RuntimeError("unavailable")
        with self.assertRaises(RuntimeError):
            self.process(sink=bad_sink)
        self.assertEqual(list(self.work.iterdir()), [])
