"""Independent generated engineering fixtures. No replacement of real labels."""
from types import SimpleNamespace
import unittest
import numpy as np
from . import Mark, difference, joint, marks, weak_pairs


def motion(t, x, temporal=False):
    return dict(seconds=t, x=x, temporal=temporal)


C = SimpleNamespace(size=40, h=220, w=320, lip=np.full(320, 70))
A, B = motion(1, .4), motion(3, .6)
P, Q = Mark(132,95,178,.2), Mark(183,93,62,.2)


class Appearance(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(difference(P, Mark(183,93,3,.2)), 5)

    def test_previous_strong_or_distant(self):
        rows = [A,B,motion(5,.8,True),motion(5,.02),motion(20,.6)]
        self.assertEqual(list(weak_pairs(rows,C)), [(0,1)])

    def test_three_consecutive(self):
        seq = {10:[P], 30:[P,Q], 31:[Q,P], 32:[P,Q]}
        self.assertIsNotNone(joint(A,B,seq,C))
        seq[31] = [Q]
        self.assertIsNone(joint(A,B,seq,C))

    def test_no_source_or_same_appearance(self):
        seq = {30:[P,Q],31:[P,Q],32:[P,Q]}
        self.assertIsNone(joint(A,B,seq,C))
        seq = {n:[P, Mark(183,93,2,.2)] for n in (10,30,31,32)}
        self.assertIsNone(joint(A,B,seq,C))

    def test_two_products_native_pixels(self):
        base = np.full((C.h,C.w,3),100,np.uint8)
        im = base.copy()
        for x, col in [(132,(180,30,30)), (183,(30,200,30))]:
            im[76:112,x-10:x+10] = col
            im[82:96,x-10:x+10] = 240
        observed = marks(im,base,C)
        self.assertEqual(len(observed),2)
        self.assertGreaterEqual(difference(*observed),30)
        self.assertEqual(marks(im,im,C),[])
        self.assertIsNotNone(joint(A,B,{n:observed for n in (10,30,31,32)},C))
