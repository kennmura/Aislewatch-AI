import unittest,cv2 as cv, numpy as np
from .motion import trace,seeds,query

def scene(gap=None,copy=False):
    frames=[]
    rng=np.random.default_rng(101)
    patch=rng.integers(30,230,(28,24,3),np.uint8)
    for i in range(41):
        im=np.full((200,320,3),20,np.uint8)
        x=30+i*2
        if i!=gap:
            im[50:78,x:x+24]=patch
        if copy: im[120:148,204:228]=patch
        frames.append(im)
    return frames

class Flow(unittest.TestCase):
    def test_no_object(self):
        self.assertEqual(seeds(np.zeros((200,320,3),np.uint8)),[])
    def test_gap(self):
        traces=trace(scene(12),[query([30,50,54,78])],list(range(41)))
        self.assertEqual(traces[0]['last'],11)
    def test_query(self):
        with self.assertRaises(ValueError): query([-1,0,50,60])
        with self.assertRaises(ValueError): query([0,0,5,0])
    def test_translation(self):
        out=trace(scene(copy=True),[query([30,50,54,78])],list(range(41)))[0]
        self.assertEqual(out['last'],40)
        self.assertLess(abs(out['track']['boxes'][-1][0]-110),4)
