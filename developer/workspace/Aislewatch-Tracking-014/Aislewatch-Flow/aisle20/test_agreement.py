import unittest
from .agreement import point,METHODS


class Agreement(unittest.TestCase):
    def test_no_departure(self):
        p=[1,.1,.1,.2,.2,.84]
        q=[1,.7,.7,.8,.8,.88]
        for arm in METHODS:
            self.assertEqual(point(p,q,p,arm),p)
            self.assertEqual(point(p,None,q,arm),p)
            self.assertEqual(point(p,q,[1,None,None,None,None,0.],arm),p)

    def test_supported(self):
        p=[1,.1,.1,.2,.2,.84]
        q=[1,.7,.7,.8,.8,.88]
        for arm in METHODS:
            self.assertEqual(point(p,q,q,arm)[1:5],q[1:5])
        with self.assertRaises(ValueError):
            point(p,q,[2,*q[1:]],"medoid")

    def test_dissent(self):
        p=[1,.1,.1,.2,.2,.84]
        a=[1,.3,.3,.4,.4,.85]
        b=[1,.6,.6,.7,.7,.95]
        for arm in METHODS:
            self.assertEqual(point(p,a,b,arm),p)
