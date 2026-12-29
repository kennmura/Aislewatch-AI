import unittest
import numpy as np
import cv2 as cv
from .onset import cluster,choose,localize


class Burst(unittest.TestCase):
    def test_compact_over_unrelated(self):
        xy=np.array([[49,53],[52,54],[46,49],[51,46],[38,43],[34,46]],float)
        uv=np.array([[0,6],[1,6],[0,5],[0,6],[5,6],[-5,5]],float)
        result=cluster(xy,uv,50,48,22)
        self.assertEqual(result["count"],4)
        self.assertLess(abs(result["x"]-50),2)

    def test_no_tracks(self):
        xy=np.array([[49,53],[52,54],[46,49],[51,46]],float)
        for uv in ([0,-6],[0,0],[6,1]):
            self.assertIsNone(cluster(xy,np.tile(uv,(4,1)),50,48,22))
        self.assertIsNone(cluster(xy+100,np.tile([0,6],(4,1)),50,48,22))

    def test_peak_not_earliest(self):
        options=[dict(t=t,score=s) for t,s in [(3.,5.),(2.8,4.),(3.1,3.)]]
        self.assertEqual(choose(options,"early")["t"],2.8)
        self.assertEqual(choose(options,"peak")["t"],3.)
        self.assertIsNone(choose([],"early"))

    def test_real_pixels(self):
        bg=np.zeros((160,220),np.uint8)
        a=bg.copy()
        a[61:85,90:114]=np.random.default_rng(131).integers(20,250,(24,24),dtype=np.uint8)
        step=lambda dy:cv.warpAffine(a,np.float32([[1,0,0],[0,1,dy]]),(220,160))
        self.assertIsNotNone(localize(bg,a,step(7),102,68,32))
        self.assertIsNone(localize(bg,a,a,102,68,32))
        self.assertIsNone(localize(a,a,step(7),102,68,32))
        self.assertIsNone(localize(bg,a,step(-7),102,68,32))
