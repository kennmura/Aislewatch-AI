"""Geometry-only motion fixtures, excluded from every accuracy estimate."""
import json
import math
import unittest

import numpy as np

from edge.pilot_equipment import Equipment
from edge.pilot_features import KINDS
from edge.pilot_state import Episode,Observation


def sample(x=120,y=130,w=80,h=60, *,contents=28,twin=False):
    f=np.zeros((360,640,3),np.uint8)
    rim=np.random.default_rng(41).integers(25,240,(h,w,3),dtype=np.uint8)
    p=max(4,round(.15*min(w,h)))
    rim[p:-p,p:-p]=contents
    f[y:y+h,x:x+w]=rim
    if twin:
        f[y:y+h,x+w+1:x+2*w+1]=rim
    return f


class EquipmentCases(unittest.TestCase):
    def test_motion_and_permanent_template(self):
        for k in ("basket","cart"):
            e=Equipment(k,(120,130,80,60))
            f=sample()
            self.assertEqual(e.step(f),((129,139,62,42),(0.,0.)))
            f[:]=0
            for i in range(1,21):
                interior,delta=e.step(sample(120+i*4,130-i*3,contents=225 if i%2 else 28))
                self.assertEqual(interior,(129+i*4,139-i*3,62,42))
                self.assertEqual(delta,(4.,-3.))
            self.assertFalse(e.lost)
            self.assertIn(e.audit["top_label"],KINDS)
            self.assertEqual(e.audit["kind"],k)
            self.assertFalse(e.audit["verified"])
            self.assertEqual(e.audit["frames"],21)
            json.dumps(e.audit,allow_nan=False)

    def test_blocked_side_cannot_reactivate(self):
        e=Equipment("cart",(120,130,80,60))
        e.step(sample())
        blocked=sample()
        blocked[130:139,120:200]=0
        self.assertIsNone(e.step(blocked))
        self.assertTrue(e.lost)
        self.assertIsNone(e.step(sample()))
        self.assertIsNone(e._rim)

    def test_equal_lookalike_disables(self):
        e=Equipment("basket",[120,130,24,32])
        self.assertIsNotNone(e.step(sample(w=24,h=32)))
        self.assertIsNone(e.step(sample(w=24,h=32,twin=True)))
        self.assertIn("Ambiguous",e.reason)
        self.assertIsNone(e.step(sample(w=24,h=32)))

    def test_bad_calibration_and_lost_source(self):
        for kind,b in [("bag",(120,130,80,60)),("cart",(0,0,18,18)),("cart",(1,1,30.0,48)),
                       ("cart",(-1,0,26,34)),("basket",(0,0,200,28))]:
            with self.assertRaises(ValueError):
                Equipment(kind,b)
        for image in (None,np.zeros((360,640,3),np.uint8),sample().astype(float),
                      sample()[:,:,0],np.zeros((720,1280,3),np.uint8)):
            self.assertIsNone(Equipment("cart",(120,130,80,60)).step(image))
        self.assertIsNone(Equipment("cart",(622,300,80,60)).step(sample()))
        e=Equipment("basket",(120,130,80,60))
        e.step(sample())
        self.assertIsNone(e.step(sample()[::2,::2]))

    def test_abrupt_object_replacement(self):
        e=Equipment("basket",(120,130,80,60))
        e.step(sample())
        self.assertIsNone(e.step(sample(x=160)))
        self.assertTrue(e.lost)

    def test_motion_relative_to_item_and_pass_through(self):
        for moves_with_cart in (False,True):
            tracker=Equipment("cart",(120,130,80,60))
            product=Episode("p","A",{"A"},learned=False)
            events=[]
            for i in range(8):
                events+=product.update(Observation(i/12,[.1,.2,.1,.1],i*.45,.5,True,prior_stock=i==0))
            px,py=155.,150.
            for i in range(20):
                interior,(dx,dy)=tracker.step(sample(x=120+i*4))
                x,y,w,h=interior
                ux,uy=(dx,dy) if moves_with_cart else (0.,0.)
                px+=ux
                py+=uy
                observed_inside=x<=px and y<=py and px+10<=x+w and py+10<=y+h
                relative=math.hypot(ux-dx,uy-dy)/10
                events+=product.update(Observation((8+i)/12,[px/640,py/360,10/640,10/360],
                              3,.4,False,container="cart" if observed_inside else None,
                              inside=observed_inside,stable=relative<.075,equipment_ok=True))
            self.assertEqual([a["kind"] for a in events],["pickup","cart"] if moves_with_cart else ["pickup"])
