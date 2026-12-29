import unittest
from .sweep import configured,diagnostic
from .test_area import source
class Guided(unittest.TestCase):
    def test_translate(self):
        r=(.1,.1,.20,.2,.35,.1,.3,.3,.1,.5,.7,.4)
        out=configured(r)
        self.assertEqual(list(out),['shelf.1','shelf.2','basket'])
        self.assertAlmostEqual(out['shelf.2'][2],.65)
        self.assertAlmostEqual(out['basket'][3],.9)
        self.assertFalse(diagnostic(source('move'),r,20,4)['qualified'])
    def test_overlap(self):
        for route in [(.1,.1,.3,.3,.25,.25,.5,.5),(.1,.1,.5,.5),(.1,.1,.4,.4,.5,.5,.6,.6)]:
            with self.assertRaises(ValueError):configured(route)
    def test_inactive_basket(self):
        r=(.2,.2,.55,.5,.2,.75,.55,.2)
        out=diagnostic(source('move'),r,20,4)
        self.assertEqual(out['unobserved']['basket.right'],[0,1,2,3])
    def test_too_small(self):
        with self.assertRaises(ValueError):diagnostic(source('move'),(.1,.1,.1,.2,.6,.6,.3,.3),20,4)
