"""Model, decision policy, bounded history, and cancellation on artificial inputs."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from edge import interaction_ml as ml, vision as v
from tools import lab_motion, view_policy


class LabMotion(unittest.TestCase):
    def test_model_shape_and_policy_binding(self):
        w,b = ml.load()
        self.assertEqual(len(w), sum(ml.LENGTHS))
        self.assertTrue(np.isfinite(b))
        self.assertTrue(np.isfinite(ml.cutoff()))
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"invalid.json"
            data = json.loads(ml.MODEL.read_text())
            data["weights"] = data["weights"][:-1]
            file.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                ml.load(file)
            with self.assertRaises(ValueError):
                ml.cutoff(weights=file)

    def test_no_false_trigger_on_blank_input(self):
        empty = np.zeros((19,14,11,12),dtype=np.float32)
        fields = ml.views(empty)
        self.assertEqual(len(fields),5)
        scores = [ml.margin(x, ml.load()) for x in fields]
        self.assertLess(ml.decision(scores,ml.cutoff()),0)
        for corrupted in [empty[:18], np.full_like(empty,np.nan)]:
            with self.assertRaises(v.VisionError):
                ml.views(corrupted)

    def test_one_spurious_view_is_insufficient(self):
        self.assertLess(ml.decision([1,-1,-1,-1,-1],0.),0)
        self.assertEqual(ml.decision([0,-1,1,-1,-1],0.),0)
        with self.assertRaises(ValueError):
            ml.decision([0,2,1,np.nan,0],0.)

    def test_decision_is_not_an_item_or_payment(self):
        d = ml.Review(model=(np.zeros(sum(ml.LENGTHS)),1.))
        d.tiles = [np.zeros((14,11,12), np.float32)]*30
        event = d.finish()
        self.assertEqual(event["kind"],"interaction_ml")
        self.assertEqual(event["offset"],6)
        self.assertIsNone(event["features"])
        self.assertNotIn("tag_id",event)
        with self.assertRaises(v.VisionError):
            d.step(b"", ml.MAX_FRAMES)
        with self.assertRaises(v.VisionError):
            ml.Review().finish()

    def test_feature_shift_does_not_wrap(self):
        s = np.zeros((20,14,11,12),np.float32)
        s[:,:,:,0] = 1
        # A positive horizontal offset should remove the entire left column.
        shifted = ml.views(s,[(1,0)])[0]
        self.assertEqual(np.concatenate(shifted).sum(),0)

    def test_full_recording_is_retained(self):
        class Long:
            history_frames = ml.MAX_FRAMES
            def step(self, raw, i):
                self.last = i
            def finish(self):
                return dict(kind="interaction_ml",offset=self.last/v.FPS,features=None,reason="test")
        def samples(*args):
            yield from range(103)
        got = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(v,"_frames",samples), \
                patch.object(v,"_jpeg",return_value=b"x"), \
                patch.object(v,"_publish",side_effect=lambda ring,*a:got.append(ring)):
            v.run("sample",False,[0,0,1,1],50,Path(tmp),threading.Event(),lambda x:None,
                  lambda x:None,lambda x:None,Long())
        self.assertEqual(got,[list(range(103))])

    def test_operating_point_uses_positive_development_scores_only(self):
        scores = np.array([-3.,-.1,.1,.2,.3,.4,.5,.6,.7,.8,-4,4])
        y = np.array([1]*10+[0]*2)
        self.assertEqual(view_policy.threshold(scores,y),-.1)
        self.assertEqual(lab_motion.summarize([0,1,0,1],[-1,.5,.7,-2])["accuracy"],.5)
