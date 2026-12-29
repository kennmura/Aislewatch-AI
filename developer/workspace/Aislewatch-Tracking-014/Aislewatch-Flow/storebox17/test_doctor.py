"""Generated-media installation tests. No real input or device access."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from storebox17 import doctor


def flags():
    return dict(version="test", h264=True, hevc=True, libx264=True, mp4=True,
                rtsp=True, capture_backend="dshow", capture_compiled=True)


class DoctorTests(unittest.TestCase):
    def test_architectures(self):
        for os_name, machine, result in [("Windows", "AMD64", "x64"), ("Linux", "x86_64", "x64"),
                                         ("Linux", "aarch64", "arm64"), ("Linux", "arm64", "arm64")]:
            self.assertEqual(doctor.architecture(os_name, machine, 64), result)
        for pair in [("Darwin", "x86_64", 64), ("Linux", "armv7l", 32), ("Windows", "ARM64", 64),
                     ("Linux", "x86_64", 32)]:
            with self.assertRaises(doctor.DiagnosticError):
                doctor.architecture(*pair)

    def test_arg_limits(self):
        for kwargs in [dict(concurrency=0), dict(concurrency=5), dict(duration=True),
                       dict(duration=61), dict(duration=9), dict(concurrency=1.5)]:
            self.assertFalse(doctor.self_check(**kwargs)["ok"])

    def test_linux_compiled_flags(self):
        outputs = {"-demuxers": b" D   rawvideo  RAW\n D d video4linux2,v4l2  Linux\n D   rtsp  RTSP\n D   concat  Concat\n D   mov,mp4  MPEG\n",
                   "-protocols": b"Input:\nfile pipe tcp rtp\nOutput:\nrtp\n",
                   "-decoders": b" VFS..D h264 H264\n V..... hevc_qsv HEVC hardware\n",
                   "-encoders": b" V....D libx264rgb RGB test\n", "-version": b"ffmpeg version 6.1.2 custom"}
        with patch.object(doctor, "execute", side_effect=lambda v, e, a, m: outputs[a[0]]):
            caps = doctor.capabilities(None, "unused", "Linux")
            self.assertTrue(caps["capture_compiled"] and caps["h264"] and caps["mp4"] and caps["rtsp"])
            self.assertEqual(caps["version"], "6.1.2")
            self.assertFalse(caps["hevc"] or caps["libx264"])

    def test_private_errors(self):
        with patch.dict(os.environ, {"AISLEWATCH_POSE_MODEL": "private_example"}):
            result = doctor.self_check()
            self.assertNotIn("private_example", json.dumps(result))
            self.assertFalse(result["ok"])
        with patch.dict(os.environ, {"AISLEWATCH_POSE_MODEL": ""}), \
             patch("edge.vision.ffmpeg", side_effect=FileNotFoundError("private_example")):
            result = doctor.self_check()
            self.assertNotIn("private_example", json.dumps(result))
            self.assertFalse(result["ok"])
            self.assertIn("FFmpeg", result["errors"][0])

    def test_disk_and_codec_failures(self):
        with patch.dict(os.environ, {"AISLEWATCH_POSE_MODEL": ""}), \
             patch("edge.vision.ffmpeg", return_value="unused"), \
             patch("storebox17.doctor.capabilities", return_value=flags()) as media, \
             patch("storebox17.doctor.shutil.disk_usage", return_value=SimpleNamespace(free=10)):
            result = doctor.self_check()
            self.assertFalse(result["ok"])
            self.assertIn("64 MiB", result["errors"][0])
            media.return_value["libx264"] = False
            self.assertIn("libx264", doctor.self_check()["errors"][0])
            media.return_value = dict(flags(), rtsp=False)
            self.assertIn("RTSP", doctor.self_check()["errors"][0])

    def test_incomplete_decode(self):
        with patch.object(doctor, "execute", return_value=b"partial"):
            with self.assertRaises(doctor.DiagnosticError):
                doctor.decoded_count(None, None, None)

    def test_missing_event(self):
        def run(source, live, zone, sensitivity, workdir, stop, frame, event, status):
            status("processing")
            for _ in range(10):
                frame(b"\xff\xd8")
        with self.assertRaisesRegex(doctor.DiagnosticError, "single shelf change"):
            doctor.process(SimpleNamespace(run=run), None, Path("generated.mp4"), 3, 10)

    def test_generated_dual_input(self):
        with tempfile.TemporaryDirectory() as d, \
             patch.object(tempfile, "tempdir", d), \
             patch.dict(os.environ, {"AISLEWATCH_POSE_MODEL": ""}), \
             patch("socket.create_connection", side_effect=AssertionError("unexpected socket")):
            result = doctor.self_check(concurrency=2, duration=10)
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(result["generated"])
            self.assertFalse(result["system"]["hardware_probed"])
            self.assertNotIn(d, json.dumps(result))
            self.assertEqual(list(Path(d).iterdir()), [])
            runs = result["benchmark"]["inputs"]
            self.assertEqual([row["shelf_change_s"] for row in runs], [3.0, 3.2])
            for row in runs:
                self.assertTrue(row["clip_decode"] and row["poster_decode"])
                self.assertEqual(row["events"], 1)
                self.assertEqual(row["previews"], 10)


if __name__ == "__main__":
    unittest.main()
