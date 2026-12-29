import unittest
from .study import refine,features
class Extent(unittest.TestCase):
    def test_missing(self):
        self.assertEqual(refine({},[None]*9),[None]*9)
    def test_no_interpolation_or_recentering(self):
        xs=[None,[22,5,26,11],None]*3
        ys=refine({'trees':[[3.,-3.]]},xs)
        self.assertEqual(ys,[None,[21.,6.,27.,10.],None]*3)
        self.assertEqual(xs[1],[22,5,26,11])
    def test_no_clipping_escape(self):
        self.assertEqual(refine({'trees':[[3.,3.]]},[[0,0,320,200]]*9),[[0,0,320,200]]*9)
    def test_bad_size(self):
        with self.assertRaises((ValueError,AssertionError)):features([[5,4,3,4]]*9)
