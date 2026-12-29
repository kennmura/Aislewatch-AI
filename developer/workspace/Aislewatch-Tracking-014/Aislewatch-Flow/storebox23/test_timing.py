"""In-memory validation. Real synthetic decoding is exercised by the rehearsal."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from .timing import cadence, fraction, pictures, prior, summarize


def series(fps, seconds=10):
    return [(i/fps, 1/fps) for i in range(round(fps*seconds))]


def native(base=30, seconds=10):
    count = base*seconds
    grabs = [1001*i for i in range(count)]
    pairs = [[t, 1001] for t in grabs]
    return dict(samples=[(t/(base*1000), 1001/(base*1000)) for t in grabs],
                packets=pairs, decoded=[p[:] for p in pairs], grabs=grabs, base=base, seconds=seconds)


class Timing(TestCase):
    def test_integer_compatibility(self):
        for fps in (*cadence.RATES, 10, 18):
            for length in (9, 10, 60, 61):
                seq = series(fps, length)
                self.assertEqual(summarize(seq), prior.summarize(seq))
        self.assertEqual(summarize([]), dict(state="unknown"))

    def test_supported_clocks_use_original_slots(self):
        for base, length in [(24,10), (30,10), (60,10), (30,20)]:
            data = native(base, length)
            self.assertEqual(summarize(data["samples"])["state"], "outside")
            r = summarize(**data)
            self.assertEqual(r["state"], "observed")
            self.assertEqual(r["native"], base*length)
            self.assertEqual(r["rational"], str(base*1000) + "/1001")
            self.assertEqual(r["counts"], {"10": 10*length, "15": 15*length-7})

    def test_no_guess_from_approximate_rate(self):
        data = native()
        data["samples"] = series(29.97)
        self.assertEqual(summarize(**data), dict(state="irregular"))
        self.assertEqual(summarize(series(29.97))["state"], "outside")
        for key in ("packets", "decoded", "grabs"):
            info = native()
            del info[key]
            self.assertEqual(summarize(**info)["state"], "irregular")

    def test_bad_period_and_ticks(self):
        for bad in (float("inf"), float("nan"), False, "x", 0, -2):
            info = native()
            info["samples"][0] = (0, bad)
            self.assertEqual(summarize(**info)["state"], "irregular")
        for bad in (0., False, -1, None):
            info = native()
            info["packets"][0][0] = bad
            self.assertEqual(summarize(**info)["state"], "irregular")

    def test_reader_disagreement_and_sampling_loss(self):
        info = native()
        del info["decoded"][34]
        self.assertEqual(summarize(**info)["state"], "irregular")
        info = native()
        del info["samples"][34]
        self.assertEqual(summarize(**info)["reason"], "SAMPLER_LOSS")

    def test_distinguish_native_gap_from_unsampled_image(self):
        info = native()
        for k in ("packets", "decoded"):
            info[k][73][1] = 2002
            del info[k][74]
        del info["grabs"][74]
        del info["samples"][74]
        del info["samples"][83]
        row = summarize(**info)
        self.assertEqual((row["missing"], row["skipped"]), ([74],[84]))
        self.assertNotIn("counts", row)

    def test_all_rational_targets_need_valid_ledger(self):
        info = native()
        ledger = fraction.targets(30000/1001, 10, 10)
        for bad in ([], ledger[1:], [ledger[0]]+ledger[:-1],
                    [[0,0,float("nan"),0]]+ledger[1:]):
            with patch.object(fraction, "targets", return_value=bad):
                self.assertEqual(summarize(**info)["state"], "irregular")

    def test_original_duration_is_not_rounded(self):
        for length in (9, 60, 61):
            self.assertEqual(summarize(**native(30,length))["state"], "irregular")
        self.assertEqual(summarize(**native())["duration_s"], "1001/100")


class Pictures(TestCase):
    def test_unknown_pixels(self):
        self.assertEqual(pictures([])["state"], "unknown")
        with self.assertRaises(ValueError):
            pictures([np.zeros((3,3,3), dtype=np.uint8)])

    def test_consecutive_only_and_buffer_reuse(self):
        im = np.zeros((320,480,3), dtype=np.uint8)
        def frames():
            for k in (0,1,0,0,0,1):
                im[1,1,0] = k
                yield im
        self.assertEqual(pictures(frames()), dict(state="repeated", decoded=6, equal_adjacent=2,
                                                   longest_run=3))

    def test_static_is_not_a_timing_failure(self):
        image = np.zeros((320,480,3), dtype=np.uint8)
        self.assertEqual(pictures([image]*5)["longest_run"], 5)
        self.assertEqual(summarize(series(25))["state"], "observed")
