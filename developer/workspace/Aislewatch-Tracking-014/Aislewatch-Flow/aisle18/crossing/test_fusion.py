"""One-to-one and origin tests using generated contacts."""
import unittest
import numpy as np
from .consensus import fuse
from .origin import support,Flow

class Tests(unittest.TestCase):
    def test_tie_one_to_one(self):
        c = dict(x=.5,end=1.,temporal=True)
        r = fuse([c,c],[dict(x=.5,seconds=1.,temporal=True)],.1)
        self.assertEqual(sum(e["matched"] for e in r),1)

    def test_spatial_rejection(self):
        c = dict(x=.5,end=1.,temporal=True)
        r = fuse([c],[dict(x=.1,seconds=1.,temporal=True)],.1)
        self.assertFalse(r[0]["matched"])

    def test_stationary(self):
        im = np.full((300,500,3),55,np.uint8)
        front = Flow(im,[(.1,.1,.9,.4)])
        self.assertEqual(support(front,[front.plate(im)]*10,dict(x=.5)),0)

    def test_texture_departure(self):
        im = np.full((300,500,3),55,np.uint8)
        front = Flow(im,[(.1,.1,.9,.4)])
        chip = np.random.default_rng(2201).integers(50,250,(26,26,3),dtype=np.uint8)
        buf = []
        for j in range(10):
            m = im.copy()
            m[92+j*4:118+j*4,235:261] = chip
            buf.append(front.plate(m))
        self.assertGreaterEqual(support(front,buf,dict(x=.5)),3)
