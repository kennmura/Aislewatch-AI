import unittest
from . import transport as k
from .test_boundary import route
from aisle18.replay import collisions
import cv2 as cv
import numpy as np


class Support(unittest.TestCase):
    def test_cascade(self):
        original = collisions([route("a",0,[.1]),route("b",0,[.4]),route("c",0,[.7])])
        bad = [route("a",0,[.3]),route("b",0,[.3]),route("c",0,[.1])]
        rows,removed = k.fallback(original,bad)
        self.assertEqual(removed,["a","b","c"])
        self.assertEqual(rows,original)

    def test_never_clear_actual_dispute(self):
        original = collisions([route("a",0,[.1]),route("b",0,[.1])])
        rows,_ = k.fallback(original,[route("a",0,[.1]),route("b",0,[.4])])
        self.assertEqual(rows[0]["disputes"],[0])

    def test_time_gap(self):
        original = [route("a",0,[.1,.3])]
        with self.assertRaises(ValueError):
            k.fallback(original,[route("a",0,[.1])])

    def test_forward_backward(self):
        a = np.random.default_rng(19001).integers(0,255,(120,120),dtype=np.uint8)
        b = cv.warpAffine(a,np.array([[1.,0.,2.],[0.,1.,3.]]),(120,120))
        motion = k.advect(a,b,np.array([.25,.25,.75,.75]))
        np.testing.assert_allclose(motion*120,[32,33,92,93],atol=.35)
        self.assertIsNone(k.advect(a*0,b,np.array([.25,.25,.75,.75])))
