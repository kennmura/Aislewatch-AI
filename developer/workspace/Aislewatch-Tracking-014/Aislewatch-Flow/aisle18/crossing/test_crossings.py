"""Generated controls for contact geometry, failures and export."""
import unittest
from threading import Event
import numpy as np
from . import Crossings,describe,labels,probability,transition,RATE
from .train import FAMILIES,produce
from .__main__ import replay,STUDY


def generated():
    base = np.full((300,500,3),64,dtype=np.uint8)
    model = Crossings(base,[(.10,.1,.9,.4)])
    for i,height in enumerate([55,45,36,27,19,12,6,0,-5,-11,-15,-6,-1,3,9,16,25,32,40,50,58,66]):
        im = base.copy()
        im[120+height:240,235:251] = 145
        if i>11:
            im[120+height:140+height,236:250] = (220,70,25)
        model.step(.5+i/RATE,im)
    return model


class Tests(unittest.TestCase):
    def test_reversal(self):
        with np.load(STUDY/"fit"/"weights.npz",allow_pickle=False) as bank:
            event, = generated().events(bank)
        self.assertTrue(event["reversal"])
        self.assertLess(event["begin"],event["end"])
        self.assertLess(event["end"],event["confirmed_at"])
        self.assertAlmostEqual(event["x"],.49,delta=.03)
        self.assertLessEqual(event["begin"],event["seconds"])
        self.assertLessEqual(event["seconds"],event["end"])

    def test_no_static(self):
        im = np.full((300,500,3),105,dtype=np.uint8)
        m = Crossings(im,[(.10,.1,.9,.4)])
        for i in range(5):
            m.step(i/RATE,im)
        self.assertEqual(m.events({}),[])

    def test_cancel(self):
        stop = Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            generated().events({},stop)

    def test_clock(self):
        m = generated()
        with self.assertRaises(ValueError):
            m.step(m.times[-1]+.25,np.zeros(m.shape,dtype=np.uint8))

    def test_shape(self):
        m = generated()
        with self.assertRaises(ValueError):
            m.step(m.times[-1]+1/RATE,np.zeros((200,300,3),dtype=np.uint8))

    def test_hidden(self):
        z = describe(np.zeros((22,28,3),dtype=np.uint8),np.zeros((22,28),bool))
        self.assertEqual(z.shape,(32,))
        self.assertEqual(float(z.sum()),0)

    def test_threshold_and_controls(self):
        self.assertTrue(labels(.0,.5,.5)["temporal"])
        self.assertFalse(labels(.95,.95,.5)["temporal"])
        self.assertFalse(labels(.95,.01,.5)["temporal"])
        self.assertFalse(labels(.01,.01,.5)["temporal"])
        self.assertTrue(labels(.01,.95,.5)["temporal"])

    def test_no_fit_crops_in_calibration(self):
        for split in ("validation","calibration"):
            with self.assertRaises(ValueError):
                produce(split,[1])
        all_ids = sum(FAMILIES.values(),[])
        self.assertEqual(len(set(all_ids)),len(all_ids))


if __name__=="__main__":
    unittest.main()
