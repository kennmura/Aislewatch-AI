"""Fixed-view, untagged placement suggestions. Deterministic fixtures only."""
import importlib.util
import unittest

import numpy as np
from edge import placement, vision

ZONES = [.06,.1,.38,.4, .55,.1,.4,.4, .08,.6,.35,.3]
SOURCE = (20,20)
SAME = (20,48)
OTHER = (18,114)
BASKET = (64,30)


def scene(*locations):
    frame = np.full((90,160,3),128,np.float32)
    for y,x in locations:
        frame[y:y+10,x:x+8] = [40,80,180]
        frame[y+3:y+6,x:x+8] = [185,80,180]
    return frame


def check(start, during, end):
    d = placement.Review(ZONES)
    d.frames = [start]*6+[during]*10+[end]*6
    event = d.finish()
    if event is None:
        return ""
    assert event["kind"]=="placement_hint" and event.get("tag_id") is None
    return event["reason"]


@unittest.skipUnless(importlib.util.find_spec("cv2"),"Requires optional OpenCV")
class Untagged(unittest.TestCase):
    def test_any_slot(self):
        for spot,label in [(SOURCE,"Shelf 1"),(SAME,"Shelf 1"),(OTHER,"Shelf 2"),(BASKET,"fixed basket")]:
            self.assertIn(label,check(scene(SOURCE),scene(),scene(spot)).split("appeared")[1])

    def test_no_change_is_quiet(self):
        self.assertFalse(check(scene(SOURCE),scene(SOURCE),scene(SOURCE)))

    def test_missing_or_ambiguous_is_unresolved(self):
        self.assertIn("unclear",check(scene(SOURCE),scene(),scene()))
        self.assertIn("unclear",check(scene(SOURCE),scene(),scene(BASKET,OTHER)))
        self.assertIn("unclear",check(scene(SOURCE,OTHER),scene(OTHER),scene(OTHER)))

    def test_basket_pass_is_insufficient(self):
        self.assertIn("unclear",check(scene(SOURCE),scene(BASKET),scene()))

    def test_duration_and_geometry(self):
        with self.assertRaises(vision.VisionError):
            placement.Review(ZONES[:4])
        with self.assertRaises(vision.VisionError):
            placement.Review(ZONES).finish()
