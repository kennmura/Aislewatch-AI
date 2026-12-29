import unittest
import numpy as np
from . import texture as x


class Controls(unittest.TestCase):
    def test_splits(self):
        s=x.GROUPS
        self.assertEqual(len(set(i for a in s.values() for i in a)),sum(map(len,s.values())))
        self.assertIn("calibration",s)

    def test_cut(self):
        neg=np.r_[np.zeros(19),.9]
        cut=x.operating(neg)
        self.assertGreater(cut,.9)
        self.assertEqual(int((neg>=cut).sum()),0)
        self.assertLess(x.operating(np.r_[np.zeros(20),.9]),.9)
        for a in (np.array([]),np.array([0,np.nan])):
            with self.assertRaises(ValueError):
                x.operating(a)

    def test_control(self):
        rgb=x.sample(47001)
        self.assertEqual(rgb.shape,(3,32,32,3))
        self.assertTrue(np.array_equal(rgb,x.sample(47001)))
        self.assertFalse(np.array_equal(rgb[0],rgb[1]))
        self.assertFalse(np.array_equal(rgb[1],rgb[2]))

    def test_pair_is_symmetric(self):
        x.setup()
        a,b,c=x.sample(47002)
        net=x.Encoder().eval()
        scores=x.scores(net,np.array([[a,b,c],[b,a,c]]))
        self.assertAlmostEqual(scores['learned'][0,0],scores['learned'][1,0],places=5)
        self.assertGreater(x.scores(net,np.array([[a,a,c]]))['learned'][0,0],.999)
