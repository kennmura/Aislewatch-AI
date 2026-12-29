"""Controlled engineering checks. No real recognition claims."""
import importlib.util
import tempfile
import unittest
import json
from pathlib import Path
from threading import Event

import numpy as np
from edge import item_tracks as it, vision

SHELVES={"Top":[.04,.08,.29,.4],"Other":[.66,.08,.3,.4]}
CART=[.30,.64,.4,.32]
ZONE=[*SHELVES["Top"],*SHELVES["Other"],*CART]
A=(52,44)
B=(252,44)
C=(146,142)
CLEAR=(151,85)


def frame(*objects):
    import cv2
    a=np.full((180,320,3),47,np.uint8)
    for (x,y),kind in objects:
        a[y-10:y+10,x-8:x+8]=[(18,75,210),(217,105,53)][kind]
        a[y-4:y+2,x-7:x+7]=[(115,212,250),(192,230,58)][kind]
        a[y+5:y+8,x-4:x+4]=(43,46,95)
    return cv2.cvtColor(cv2.resize(a,(640,360),interpolation=cv2.INTER_NEAREST),
                        cv2.COLOR_BGR2YUV_I420).tobytes()


def path(dest):
    def move(a,b):
        return [(round(a[0]+(b[0]-a[0])*i/5),round(a[1]+(b[1]-a[1])*i/5)) for i in range(1,6)]
    return [A]*5+move(A,CLEAR)+move(CLEAR,dest)+[dest]*6


def fixture(dest):
    return [frame((p,0)) for p in path(dest)]


def track(frames,**kw):
    t=it.Tracker(SHELVES,CART,**kw)
    for i,r in enumerate(frames):
        t.step(r,i)
    return t.finish()


@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV required')
class ItemTracker(unittest.TestCase):
    def test_multiple_destinations(self):
        for dest,key in [(A,'Top'),(B,'Other'),((285,54),'Other'),(C,'Basket'),(CLEAR,None)]:
            with self.subTest(dest=dest):
                rows=track(fixture(dest))
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]['destination'],key)
                self.assertFalse(rows[0]['verified'])
                self.assertTrue(rows[0]['review_required'])
                json.dumps(rows,allow_nan=False)

    def test_losses_and_transit(self):
        for f in [fixture(C)[:15],fixture(B)[:13]+[frame()]*7,
                  fixture(C)[:-4]+[frame()]*7]:
            rows=track(f)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['state'],'open')

    def test_short_departure_is_not_a_return(self):
        base=(85,44)
        outside=(117,44)
        f=[frame((base,0))]*6+[frame((outside,0))]*2+[frame((base,0))]*7
        rows=track(f)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['state'],'open')

    def test_view_cut_cannot_resolve_a_path(self):
        bright=bytes([230])*vision.SIZE+bytes([128])*(vision.SIZE//2)
        rows=track(fixture(B)[:13]+[bright]*7)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['state'],'open')

    def test_no_pickup(self):
        self.assertEqual(track([frame((A,0))]*15),[])
        self.assertEqual(track([frame((A,0))]*6+[frame()]*12),[])
        self.assertEqual(track([frame()]*5+[frame((C,0))]*5),[])

    def test_duplicate_destination(self):
        f=fixture(C)[:15]+[frame((C,0),((173,142),0))]*6
        rows=track(f)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['state'],'open')

    def test_wrist_holds_item_open(self):
        t=it.Tracker(SHELVES,CART)
        for i,r in enumerate(fixture(C)):
            t.step(r,i,hands=[(C[0]/320,C[1]/180)])
        self.assertEqual(t.finish()[0]['state'],'open')

    def test_two_distinct_products(self):
        # Separate lanes. Both boxes move at once.
        first=[(x,36) for x,y in path(B)]
        second=[(x,y+21 if i<8 else y+5) for i,(x,y) in enumerate(path(C))]
        rows=track([frame((p,0),(q,1)) for p,q in zip(first,second)])
        self.assertEqual(sorted(r['state'] for r in rows),['basket','shelf'])

    def test_per_product_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            v=d/'recording.mp4'
            vision._encode(fixture(B),v)
            events=[]
            vision.run(str(v),False,ZONE,50,d,Event(),lambda _:None,events.append,lambda _:None,
                       cue_detector=it.Review(ZONE))
            self.assertEqual(len(events),1)
            self.assertEqual(events[0]['track']['destination'],'Shelf 2')
            self.assertEqual(events[0]['clip_start'],0)
            self.assertTrue(events[0]['clip'].is_file())

    def test_bad_zones_and_truncation(self):
        with self.assertRaises(vision.VisionError):
            it.Tracker(SHELVES,SHELVES['Top'])
        t=it.Tracker(SHELVES)
        with self.assertRaises(vision.VisionError):
            t.step(frame(),3)
        with self.assertRaises(vision.VisionError):
            t.step(b'',0)
