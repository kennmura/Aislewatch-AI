import unittest
import numpy as np
from . import points as p


class Checks(unittest.TestCase):
    def test_clean(self):
        history,frames=p.render(82300,"ordinary")
        result=p.audit(frames,history)
        self.assertEqual(result["native"]["direction"],1)
        self.assertEqual(result["native"]["reverse"],-1)
        swapped=[*history[:-1],history[-1][::-1]]
        self.assertEqual(p.audit(frames,swapped)["native"]["direction"],-1)

    def test_middle_loss(self):
        history,frames=p.render(82300,"gap")
        row=p.audit(frames,history)
        self.assertEqual(row["native"]["direction"],0)
        self.assertEqual(row["ends"]["direction"],1)

    def test_no_completion_from_partial_evidence(self):
        for kind in ("copies","missing","gap","overlap"):
            for i in range(82300,82303):
                hist,images=p.render(i,kind)
                row=p.audit(images,hist)
                self.assertEqual(row["native"]["direction"],0,kind)

    def test_grid(self):
        h,f=p.render(82300,"ordinary")
        for fs in [f[1:],f+[f[0]],f[:3]+[f[0][:-1]]]:
            with self.assertRaises(ValueError):
                p.audit(fs,h)

    def test_contradiction(self):
        for v in (-1,0,1):
            self.assertEqual(p.resolve(dict(both=0,visual=-1,motion=1),v),0)
            self.assertEqual(p.resolve(dict(both=-1,visual=-1,motion=-1),v),-1)
            self.assertEqual(p.resolve(dict(both=0,visual=0,motion=0),v),0)
        self.assertEqual(p.resolve(dict(both=0,motion=1,visual=0),1),1)
        self.assertEqual(p.resolve(dict(both=0,motion=1,visual=0),-1),0)

    def test_exclusion(self):
        history,frames=p.render(82300,"ordinary")
        others=[[],[],[history[-1][0]]]
        self.assertEqual(p.audit(frames,history,others)["native"]["direction"],0)
        self.assertEqual(p.vote([[4,1],[0,5]]),0)
        self.assertEqual(p.vote([[2,0],[0,5]]),0)
        self.assertEqual(p.vote([[0,5],[3,0]]),-1)
        self.assertEqual(p.vote([[0,5],[0,0]]),0)

    def test_no_held_out_adjustment(self):
        self.assertEqual((p.SEEDS.start,p.SEEDS.stop),(82400,82500))
