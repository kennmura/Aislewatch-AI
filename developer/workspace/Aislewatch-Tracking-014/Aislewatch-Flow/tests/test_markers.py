"""Marker state-machine units and an optional single, static print-read check."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from edge import markers as m
from edge.vision import VisionError, W, H, NBYTES

ZONE = [.30, .20, .35, .50]
IN = (12, .42, .4)
OUT = (12, .22, .4)
EDGE = (12, .30, .4)


class Crossing(unittest.TestCase):
    def events(self, mode, rows):
        detector = m.Crossings(mode, ZONE)
        return [item for i, points in enumerate(rows) if (item := detector.step(points, i))]

    def test_shelf_removal_and_return_are_separate_observations(self):
        rows = [[IN]]*3 + [[EDGE]]*2 + [[OUT]]*5 + [[IN]]*5
        events = self.events("tag_shelf", rows)
        self.assertEqual([e["kind"] for e in events], ["item_removed", "item_returned"])
        self.assertEqual([e["offset"] for e in events], [1.,2.])
        for e in events:
            self.assertIsNone(e["features"])
            self.assertEqual(e["tag_id"],12)
            self.assertIn("12",e["reason"])

    def test_entry_modes_require_crossing(self):
        for mode, cue in (("tag_basket","basket_transfer"), ("tag_checkout","checkout_seen"),
                          ("tag_exit","exit_crossing")):
            with self.subTest(mode=mode):
                rows = [[IN]]*4 + [[OUT]]*3 + [[IN]]*7
                self.assertEqual([e["kind"] for e in self.events(mode, rows)], [cue])
                for short in ([[IN]]*6, [[OUT]]*2+[[IN]]*5, [[OUT]]*5+[[IN]]*2):
                    self.assertFalse(self.events(mode, short))

    def test_loss_jitter_ambiguity_and_jumps_abstain(self):
        before, after = [[IN]]*3, [[OUT]]*4
        for mid in ([[]], [[IN, OUT]], [[EDGE]]*7, [[(12, .95, .40)]],
                    [[(12, float("nan"),.40)]], [[(16,.36,.40)]]):
            with self.subTest(mid=mid):
                self.assertFalse(self.events("tag_shelf", before+mid+after))
        self.assertFalse(self.events("tag_shelf", before + [[OUT]]*2 + [[IN]]*4))
        self.assertFalse(self.events("tag_shelf", [[IN, (1,.4,.52)]]*4 + [[OUT,(1,.21,.52)]]*3))
        tracker=m.Crossings("tag_shelf",ZONE)
        for i,p in enumerate([IN]*4 + [OUT]*4):
            self.assertIsNone(tracker.step([p],i + (2 if i >= 4 else 0)))

    def test_independent_units_and_tag_boundaries(self):
        events=self.events("tag_shelf", [[(0,.39,.52),(99,.52,.49)]]*4 +
                           [[(0,.21,.52),(99,.50,.45)]]*4 +
                           [[(0,.21,.52),(99,.69,.45)]]*4)
        self.assertEqual([e["tag_id"] for e in events], [0,99])
        self.assertFalse(self.events("tag_shelf", [[(100,.39,.52)]]*4+ [[(100,.21,.52)]]*4))

    def test_zone_validation_and_optional_dependency(self):
        for z in ([0,0,1,1], [0,0,.04,.7], [0,0,.2,2], [], None, [0,0,np.nan,.1]):
            self.assertFalse(m.valid_zone(z))
            with self.assertRaises(VisionError):
                m.Markers("tag_shelf",z)
        with self.assertRaises(VisionError):
            m.Markers("unknown",ZONE)
        self.assertTrue(m.valid_zone(ZONE))
        with patch.dict("sys.modules", {"cv2":None}):
            self.assertFalse(m.available())
            with self.assertRaises(VisionError):
                m.Markers("tag_checkout",ZONE)

    @unittest.skipUnless(m.available(), "OpenCV with ArUco support required")
    def test_static_png_roundtrip(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"tag-12.png"
            m.print_marker(12,path)
            with self.assertRaises(FileExistsError):
                m.print_marker(12,path)
            with Image.open(path) as src:
                gray=Image.new("L",(W,H),255)
                gray.paste(src.resize((96,96), Image.Resampling.NEAREST), (202,100))
            raw=gray.tobytes()+bytes([128])*(NBYTES-W*H)
            reader=m.Markers("tag_shelf",ZONE)
            points=reader.positions(raw)
            self.assertEqual([row[0] for row in points],[12])
            self.assertAlmostEqual(points[0][1],250/W,places=2)
            self.assertAlmostEqual(points[0][2],148/H,places=2)
            self.assertIsNone(reader.step(raw,0))
            self.assertIsNone(reader.finish())
            self.assertFalse(reader.positions(bytes(NBYTES)))
            for key in (-1,100):
                with self.assertRaises(ValueError):
                    m.print_marker(key,Path(folder)/"invalid.png")
