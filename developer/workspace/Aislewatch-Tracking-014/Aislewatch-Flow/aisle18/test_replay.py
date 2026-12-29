"""Regression tests for repeat controls and changed diagnostics."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from aisle16.follow import signature
from .test_measure import prediction
from .repeat import continues,already_held
from .measure import output,verified
from .verify import check


class TestRepeat(unittest.TestCase):
    def test_choose_one_complete_track(self):
        from .vote import choose
        a,b = prediction(),prediction()
        a["proposal"] = b["proposal"] = 1.0
        a["points"][2][5] = .3
        self.assertEqual(choose([a,b],False)[0],1)
        b["points"][4][1:5] = [None]*4
        self.assertEqual(choose([a,b],False)[0],0)
        self.assertEqual(choose([a,a],False)[0],0)
        self.assertEqual(b["points"][4][1:5],[None]*4)
        b["item_id"] = "not-the-same"
        with self.assertRaises(ValueError):
            choose([a,b],False)

    def test_three_observed_required(self):
        a,b = prediction("a"),prediction("b")
        b["seed_time"] = .2
        a["points"] = a["points"][:3]
        self.assertTrue(continues(a,b))
        a["points"][1][1:5] = [None]*4
        self.assertFalse(continues(a,b))

    def test_single_proximity_does_not_merge(self):
        a,b = prediction("a"),prediction("b")
        b["seed_time"] = 1.
        for i,p in enumerate(a["points"]):
            if i!=10:
                p[1:5]=[.4,.4,.6,.6]
        self.assertFalse(continues(a,b))
        b["seed_time"] = 10.
        self.assertFalse(continues(a,b))

    def test_incoming_before_trigger(self):
        image = np.zeros((24,24,3),np.uint8)
        image[3:12,10:] = (30,220,100)
        seed = signature(image)
        obs = {t:(.7,seed) for t in (1,2,3)}
        self.assertTrue(already_held(obs,1.,seed))
        self.assertFalse(already_held(obs,.2,seed))
        obs[2] = (-.4,seed)
        self.assertFalse(already_held(obs,1.,seed))

    def test_changed_prediction_fails(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"predictions.json").write_text(json.dumps({"merl1":"0"*64}))
            (folder/"merl1.json").write_text("{}")
            with self.assertRaises(ValueError):
                verified(folder,"merl1")

    def test_omissions_do_not_pass(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"report"
            rows = {"metrics":[dict(subset="example",a=2)]}
            output(folder,rows)
            with self.assertRaises(ValueError):
                check(folder,{"metrics":[]})
            (folder/"metrics.csv").write_text("subset,a")
            with self.assertRaises(ValueError):
                check(folder,rows)
