"""Video and policy checks, separate from accuracy measurements."""
import cv2 as cv
import numpy as np
import unittest
from pathlib import Path
from aisle16.engine import Engine,Zone,replay
from aisle16.follow import iou,pixel,xyxy
from aisle16.score import match,metrics
from aisle16.simulation import synthetic
from aisle16.front import Front
from aisle16.pairs import desc,pair,predict
from release16 import Audit
from threading import Event
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)
        cls.pic=np.zeros((360,640,3),np.uint8)
        cls.zone=Zone('left','shelf',(0.,0.,.33,1.))
    def test_iou_is_scale_independent(self):
        self.assertAlmostEqual(iou([.5,.3,.02,.05],[.5,.3,.02,.05]),1)
        self.assertAlmostEqual(iou([0,0,30,30],[10,0,30,30]),.5)
        self.assertAlmostEqual(iou([0,0,.3,.3],[.1,0,.3,.3]),.5)
    def test_miss_is_zero(self):
        self.assertEqual(match([[0,None,None,None,None,0]],(.1,.1,.2,.2),0.),0)
        self.assertEqual(match([[.5,.1,.1,.2,.2,1]],(.1,.1,.2,.2),0.),0)
    def test_unseen_negative(self):
        d=metrics([dict(label='yes',model=1),dict(label='uncertain',model=1)],'model')
        self.assertIsNone(d['fpr'])
        self.assertFalse(d['point_pass'])
    def test_roundtrip(self):
        b=(300,64,50,40)
        self.assertEqual(pixel(xyxy(b,self.pic),self.pic),b)
    def test_invalid_zone(self):
        with self.assertRaises(ValueError):Engine([self.zone,self.zone])
        with self.assertRaises(ValueError):Engine([self.zone],rim={'id':'u'})
    def test_no_evidence(self):
        z=Engine([self.zone],overhead=True)
        for i in range(8):z.step(i/10,self.pic)
        self.assertFalse(z.result()['tracks'])
        with self.assertRaises(ValueError):z.step(.5,self.pic)
        with self.assertRaises(ValueError):z.step(2,self.pic)
    def test_discontinuity(self):
        z=Engine([self.zone])
        z.step(0,self.pic)
        with self.assertRaises(ValueError):z.step(.1,255-self.pic)
    def test_resumed_gap_never_creates_observation(self):
        item=dict(item_id='A')
        z=Audit(item,[self.zone])
        z.update([0,.03,.25,.13,.4,.9],self.pic)
        z.update([.1,None,None,None,None,0],self.pic)
        self.assertTrue(z.stopped)
        self.assertEqual(z.result()['kind'],'unresolved')
    def test_known_zones(self):
        for k,key in enumerate(['B','A','basket']):
            r=synthetic(31,k)
            self.assertEqual(r['tracks'][0]['placement']['destination'],key)
            self.assertFalse(r['tracks'][0]['placement']['verified'])
            self.assertFalse(r['alerts_enabled'])
    def test_model_order(self):
        q=np.random.default_rng(1)
        a,b=[desc(q.integers(0,255,(28,32,3),dtype=np.uint8)) for _ in range(2)]
        v=predict([pair(a,b),pair(b,a)])
        self.assertAlmostEqual(v[0],v[1],places=4)
    def test_reject_network(self):
        with self.assertRaises(ValueError):replay('https://example.org/no.mp4',[self.zone])
if __name__=='__main__':unittest.main()
