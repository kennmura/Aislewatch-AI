"""Counterexamples to erroneous link credit on the retired diagnostic."""
import unittest
import numpy as np
from copy import deepcopy
from .measure import midpoints,consensus,reading,match,collisions,read,reviews,ROOT,CASES
from .locator import samples
from .path import path_decision
from .nano import config
from pathlib import Path
from tempfile import TemporaryDirectory


def reference(name="x"):
    r = dict(case=name,file="a",source_frame=0,carry_frame=20,fps=10)
    for step in ("source","carry"):
        r.update({step+"_"+k:v for k,v in zip(["x1","y1","x2","y2"],[.1,.1,.3,.3])})
    return r


def target(name="x"):
    return {k:(.1,.1,.3,.3) for k in midpoints(reference(name))}


def prediction(key="1"):
    return dict(item_id=key,points=[[n/10,.1,.1,.3,.3,1.] for n in range(21)],disputes=[])


class Checks(unittest.TestCase):
    def test_midpoint_switch(self):
        tr = prediction()
        for p in tr["points"][9:12]:
            p[1:5] = [.4,.4,.6,.6]
        row, = match([reference()],[tr],target())
        self.assertEqual((row["endpoint_match"],row["five_point"]),(1,0))

    def test_hidden(self):
        boxes = target()
        boxes["x",10] = None
        row, = match([reference()],[prediction()],boxes)
        self.assertEqual(row["five_point"],0)
        self.assertEqual(row["visible"],0)

    def test_multicredit(self):
        result = match([reference(),reference("y")],[prediction()],{**target(),**target("y")})
        self.assertEqual(sum(v["five_point"] for v in result),1)
        with self.assertRaises(ValueError):
            match([reference()],[prediction(),prediction()],target())

    def test_collisions_per_subset(self):
        a,b = prediction(),prediction("2")
        self.assertTrue(all(t["disputes"] for t in collisions([a,b])))
        self.assertFalse(collisions([a])[0]["disputes"])

    def test_gap(self):
        tr = prediction()
        del tr["points"][6:9]
        row, = match([reference()],[tr],target())
        self.assertEqual((row["gap"],row["endpoint_match"],row["five_point"]),(1,0,0))

    def test_time_limit(self):
        tr = prediction()
        tr["points"] = tr["points"][1:]
        self.assertEqual(match([reference()],[tr],target())[0]["five_point"],1)
        tr["points"][0][0] += 1.e-5
        self.assertEqual(match([reference()],[tr],target())[0]["five_point"],0)

    def test_adjudication(self):
        a = "clear",(.1,.1,.3,.3)
        b = "partial",(.4,.4,.7,.7)
        with self.assertRaises(ValueError):
            consensus(a,b)
        self.assertEqual(consensus(a,b,b)[1],b[1])
        self.assertIsNone(consensus(a,b,("uncertain",None))[1])
        self.assertIsNone(consensus(("hidden",None),("hidden",None))[1])

    def test_bad_records(self):
        row = dict(case="x",frame="10",visibility="clear",x1="0",y1="0",x2="1",y2="1")
        for rs in [[],[row,row],[dict(row,y2="nan")],[dict(row,visibility="hidden")]]:
            with self.assertRaises(ValueError):
                reading(rs,{("x",10)})

    def test_review_denominator(self):
        labels = sum([read(ROOT/(key+"-items.csv")) for key in CASES],[])
        boxes,rows = reviews(labels)
        self.assertEqual((len(boxes),len(rows)),(69,69))

    def test_no_reuse(self):
        with self.assertRaises(ValueError):
            samples("calibration",[np.ones((10,10,3))])

    def test_model_config(self):
        with TemporaryDirectory() as tmp:
            for name in ("head","backbone"):
                (Path(tmp)/(name+".onnx")).write_bytes(b"x")
            with self.assertRaises(ValueError):
                config(Path(tmp),1)

    def test_direction(self):
        for z,ok in [([-.7,-.5,.6,1.2],True),([1.2,.6,-.5,-.7],False),
                     ([.7,.9,1.1,1.3],False),([-.6,-.7,.8],False)]:
            path = [(i/10,y,i) for i,y in enumerate(z)]
            self.assertEqual(path_decision(path,{})["direction"],ok)

    def test_broken_direction(self):
        p = [(0,-.7,0),(.1,-.5,1),(.7,.6,2),(.8,1.2,3)]
        self.assertFalse(path_decision(p,{})["direction"])


if __name__=="__main__":
    unittest.main()
