"""Engineering checks for evidence windows. No claim about retail recognition."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
import numpy as np

from edge import vision as v


class ScheduledCues:
    """Inject decisions at known sample indices so tests isolate capture timing."""
    def __init__(self, cues, at_end=None):
        self.cues = cues
        self.index = -1
        self.done = False
        self.at_end = at_end

    def step(self, raw, index):
        assert isinstance(raw, bytes) and len(raw) == v.NBYTES
        assert index == self.index+1
        self.index = index
        if index in self.cues:
            return self.event(self.cues[index])

    def event(self, peak):
        return dict(kind="shelf_change", offset=peak/v.FPS, reason="Test observation",
                    feature_source="custom", features={k:0.01 for k in v.FIELDS})

    def finish(self):
        self.done = True
        if self.at_end is not None:
            return self.event(self.at_end)


@patch.dict(os.environ, AISLEWATCH_POSE_MODEL="")
class EvidenceWindow(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.stop = Event()
        self.published, self.replaced = [], []

    def frames(self, n):
        for i in range(n):
            yield bytes([16 + i]) * v.SIZE + bytes([128]) * (v.SIZE//2)

    def execute(self, cues, n, *, live=True, callback=None):
        self.cues = cues
        with patch.object(v, "_frames", return_value=self.frames(n)), \
                patch.object(v.Detector, "step", side_effect=AssertionError("duplicate detector")):
            v.run("unused", live, [0,0,1,1], 50, self.work, self.stop, lambda _:None,
                  callback or self.record, lambda _:None, cue_detector=cues)

    def record(self, item):
        self.published.append((self.cues.index, item))
        def update(extension):
            copied = self.work / ("final-"+str(item["offset"])+".mp4")
            extension["clip"].replace(copied)
            self.replaced.append((self.cues.index, item["offset"], dict(extension, clip=copied)))
        return update

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_preliminary_then_exact_peak_window(self):
        self.execute(ScheduledCues({74:70}), 107)
        self.assertEqual(len(self.published), 1)
        self.assertEqual(len(self.replaced), 1)
        tick, early = self.published[0]
        self.assertEqual(tick, 75)
        self.assertEqual(early["feature_source"], "custom")
        self.assertEqual(early["duration"], 8.6)
        self.assertTrue(early["extending"])
        tick, peak, item = self.replaced[0]
        self.assertEqual(tick, 94)
        self.assertEqual(peak, 14)
        self.assertEqual(set(item), {"clip","clip_start","duration"})
        self.assertEqual((item["clip_start"], item["duration"]), (4,15))
        # Decode the actual stored result. Each source sample has a distinct luma.
        data = subprocess.check_output(["ffmpeg","-v","error","-xerror","-i",str(item["clip"]),
                                        "-pix_fmt","yuv420p","-f","rawvideo","pipe:1"])
        y = np.frombuffer(data, dtype=np.uint8).reshape((-1,v.NBYTES))[:,0]
        np.testing.assert_allclose(y, 16+np.arange(20,95), atol=2)
        self.assertEqual(set(self.work.iterdir()), {early["poster"],early["clip"],item["clip"]})

    @staticmethod
    def fake_encode(frames, clip):
        clip.write_bytes(bytes(frame[0] for frame in frames))

    def test_overlapping_peak_windows_and_short_history(self):
        with patch.object(v,"_encode",self.fake_encode):
            self.execute(ScheduledCues({6:4, 7:7, 16:9}), 60)
        self.assertEqual([tick for tick, _ in self.published], [7,8,17])
        self.assertEqual([tick for tick, _, _ in self.replaced], [28,31,33])
        for tick, peak, item in self.replaced:
            self.assertEqual(item["clip_start"], 0)
            self.assertEqual(item["duration"], peak + 5)
            self.assertEqual(item["clip"].read_bytes(), bytes(range(16,16+tick+1)))

    def test_custom_import_publishes_once_and_flushes_at_end(self):
        cues = ScheduledCues({63:60, 90:87}, at_end=98)
        with patch.object(v,"_encode",self.fake_encode):
            self.execute(cues, 100, live=False)
        self.assertTrue(cues.done)
        self.assertEqual([e["offset"] for _,e in self.published], [12,17.4,19.6])
        self.assertEqual([e["duration"] for _,e in self.published], [15,12.6,10.4])
        self.assertFalse(self.replaced)
        self.assertFalse(any(e.get("extending") for _,e in self.published))

    def test_stop_after_alert_keeps_only_initial_media(self):
        def stop_after(item):
            replace = self.record(item)
            self.stop.set()
            return replace
        with patch.object(v,"_encode",self.fake_encode):
            self.execute(ScheduledCues({55:50}), 100, callback=stop_after)
        self.assertFalse(self.replaced)
        self.assertEqual(len(self.published), 1)
        self.assertEqual(len(list(self.work.iterdir())), 2)

    def test_extension_failure_leaves_alert_and_monitoring_intact(self):
        def sink(item):
            self.published.append((self.cues.index,item))
            def replace(_):
                raise OSError("simulated unavailable file")
            return replace
        with patch.object(v,"_encode",self.fake_encode), self.assertLogs("aislewatch.evidence", "WARNING"):
            self.execute(ScheduledCues({32:30, 80:76}), 120, callback=sink)
        self.assertEqual(len(self.published), 2)
        self.assertEqual(len(list(self.work.iterdir())), 4)
