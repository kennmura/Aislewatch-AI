import unittest
from .area import assess
import numpy as np
from storebox23.timing import pictures
ZONE={'shelf':(.2,.2,.8,.8)}
def source(mode='overlay'):
    for n in range(80):
        a=np.full((320,480,3),100,np.uint8)
        a[:40,:,:]=n
        if mode=='flicker':a[64:256,96:384]+=n
        if mode=='move' or mode=='stall' and n<40:
            x=100+n*5%220
            a[80:215,x:x+50]=210
        yield (n/20,a)
class AreaTests(unittest.TestCase):
    def test_prior_misses_clock(self):
        self.assertEqual(pictures(a for t,a in source())['state'],'changing')
        self.assertEqual(assess(source(),ZONE,20,4)['unobserved'],{'shelf':[0,1,2,3]})
    def test_brightness_not_motion(self):
        self.assertEqual(assess(source('flicker'),ZONE,20,4)['unobserved'],{'shelf':[0,1,2,3]})
    def test_hold(self):
        self.assertEqual(assess(source('stall'),ZONE,20,4)['unobserved'],{'shelf':[2,3]})
    def test_visible(self):
        r=assess(source('move'),ZONE,20,4)
        self.assertEqual(r['state'],'changes_seen')
        self.assertFalse(r['qualified'])
    def test_each(self):
        r=assess(source('move'),dict(ZONE,basket=(.8,.2,.999,.8)),20,4)
        self.assertEqual(r['unobserved'],{'basket':[0,1,2,3]})
    def test_corrupt(self):
        for z in ({},dict(shelf=[0,-.1,1,1]),dict(shelf=[0,0,.01,.1]),dict(shelf=[0,0,.5,float('nan')])):
            with self.assertRaises(ValueError):assess(source(),z,20,4)
        with self.assertRaises(ValueError):assess(list(source())[:-1],ZONE,20,4)
        with self.assertRaises(ValueError):assess([(0.,a) for _,a in source()],ZONE,20,4)
