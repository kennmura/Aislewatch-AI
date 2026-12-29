"""No external input, devices, downloads, alerts or fitting."""
import io
import json
import subprocess
import tempfile
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from unittest import TestCase
from unittest.mock import patch

from . import __main__ as cli, config, engine as e, hardware


class BenchTests(TestCase):
    def test_isolated_worker_uses_staged_data_only(self):
        row = cli.isolated(1, 1, "saturation", False)
        self.assertTrue(row["reliability"]["run_complete"])
        self.assertFalse(row["qualification_eligible"] or row["assisted"])
        self.assertEqual((row["alerts_sent"], row["real_store_hours"], row["cameras_connected"]),
                         (0, 0, 0))
        self.assertTrue(row["hardware"]["architecture"])
        self.assertNotIn(str(config.HERE), str(row))

    def test_must_not_overwrite_previous_result(self):
        with tempfile.TemporaryDirectory(dir=config.HERE) as temp, patch.object(cli, "isolated") as run:
            existing = Path(temp) / "r-old.json"
            existing.write_bytes(b"fixture")
            with patch.object(config, "HERE", Path(temp)), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--save", "old"]), 2)
            self.assertEqual(existing.read_bytes(), b"fixture")
            run.assert_not_called()

    def test_bounds_and_paths(self):
        for invalid in ((9, 1, "paced"), (True, 1, "paced"), (1, 0, "paced"), (1, 5, "paced"),
                        (1, 1, "live")):
            with self.assertRaises(ValueError):
                config.validate(*invalid)
        for name in ("../a", "X:", "//server", "a/b", "file.mp4", "a"*21, "", "a "):
            with self.assertRaises(ValueError):
                config.report_path(name)
        self.assertLess(config.path_length(config.HERE / ("r-" + "t"*20 + ".json")), 248)
        self.assertLess(config.path_length(config.HERE / "w34-xxxxxxxx.tmp"), 248)
        with self.assertRaises(ValueError):
            config.path_length("𐍈"*124)

    def test_no_external_input_or_leaky_args(self):
        with patch.object(cli, "isolated") as run, redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                cli.main(["--input", "private-location"])
            self.assertNotIn("private-location", errors.getvalue())
            run.assert_not_called()

    def test_changed_fixture_stops_before_worker(self):
        with patch.dict(config.PINS, {config.SAMPLE: "0"*64}), patch.object(cli, "isolated") as run:
            with redirect_stdout(io.StringIO()) as raw:
                self.assertEqual(cli.main([]), 2)
            self.assertFalse(json.loads(raw.getvalue())["qualification_eligible"])
            run.assert_not_called()

    def test_timeout_and_broken_output_are_not_success(self):
        cases = (subprocess.TimeoutExpired("test", 1), OSError("private path"))
        for error in cases:
            with patch.object(subprocess, "run", side_effect=error):
                report = cli.isolated(1, 1, "paced", False)
                self.assertFalse(report["reliability"]["run_complete"])
                self.assertNotIn("private path", str(report))
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"{}")):
            self.assertEqual(cli.isolated(1, 1, "paced", False)["error"], "worker_or_runtime_error")

    def test_system_gpu_aggregation(self):
        k = "_luid_0x00000000_0x0000000a_phys_0_eng_1_engtype_3D"
        readings = [("pid_10"+k, 25), ("pid_11"+k, 15),
                    ("pid_11"+k.replace("eng_1", "eng_2"), 38), ("_Total", 90)]
        self.assertEqual(hardware.busiest(readings, 10), (40, 25))
        self.assertEqual(hardware.busiest(readings, 99), (40, None))
        self.assertEqual(hardware.busiest([], 1), (None, None))

    def test_storage_probe_closes_even_after_error(self):
        before = set(config.HERE.iterdir())
        with patch.object(e.os, "fsync", side_effect=OSError()):
            with self.assertRaises(OSError):
                e.disk_probe(True)
        self.assertEqual(before, set(config.HERE.iterdir()))

    def test_real_classifier_and_decimation(self):
        config.verify()
        record = e.one_clip(False, e.clock(), e.ml.load())
        result = e.summarize([record], 1, 1, 1)
        frame = result["frames"]
        self.assertEqual((frame["decoded"], frame["intentionally_unsampled"], frame["processed"]),
                         (120, 80, 40))
        self.assertEqual(frame["dropped_analysis"], 0)
        self.assertEqual(result["latency_ms"]["score"]["n"], 1)
        self.assertTrue(result["reliability"]["run_complete"])

    def test_overdue_stream_kept_out_of_scoring(self):
        config.verify()
        with patch.object(e.ml.Review, "finish") as finish:
            record = e.one_clip(True, e.clock()-15, e.ml.load())
            result = e.summarize([record], 1, 1, 1)
            finish.assert_not_called()
        self.assertEqual(result["frames"]["deadline_skips"], 40)
        self.assertEqual(result["frames"]["missing_source"], 0)
        self.assertFalse(result["reliability"]["run_complete"])

    def test_decode_interruption_and_release(self):
        class Interrupted:
            closed = False
            def isOpened(self): return True
            def get(self, key):
                return {e.cv2.CAP_PROP_FRAME_COUNT: 120, e.cv2.CAP_PROP_FPS: 15,
                        e.cv2.CAP_PROP_FRAME_WIDTH: 640, e.cv2.CAP_PROP_FRAME_HEIGHT: 360}[key]
            def read(self): return False, None
            def release(self): self.closed = True
        cap = Interrupted()
        with patch.object(e.cv2, "VideoCapture", return_value=cap):
            result = e.summarize([e.one_clip(False, e.clock(), e.ml.load())], 1, 1, 1)
        self.assertTrue(cap.closed)
        self.assertEqual(result["frames"]["missing_source"], 120)
        self.assertEqual(result["frames"]["dropped_analysis"], 40)
        self.assertEqual(result["reliability"]["errors"]["decode_errors"], 1)

    def test_size_and_nearest_rank(self):
        raw = cli.serialize({"x": "data"})
        self.assertEqual(json.loads(raw)["report_bytes"], len(raw))
        self.assertEqual(e.stats(range(1, 101))["p95"], 95)
        self.assertIsNone(e.stats([])["p99"])
