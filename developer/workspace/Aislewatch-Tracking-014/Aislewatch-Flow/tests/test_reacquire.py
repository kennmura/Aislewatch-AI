"""Controlled appearance tests for short occlusions. No retail accuracy claims."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from edge import item_tracks, reacquire


def package():
    """Deterministic asymmetric label with banding and cap, BGR."""
    a = np.full((26,20,3),(45,75,225),np.uint8)
    a[4:11,2:-2]=(215,230,240)
    a[16:21,3:-4]=(57,55,45)
    a[:2,:]=(120,160,190)
    a[5:10,4:14:3]=(35,45,55)
    a[:,0]//=2
    return a


def background():
    # Fixed shelves, packets of varying widths, sensor noise and a crossing aisle.
    rng=np.random.default_rng(7)
    a=rng.integers(40,72,size=(180,320,3),dtype=np.uint8)
    a[29:32,:]=(138,126,110)
    a[93:96,:]=(124,110,92)
    for x in range(5,310,24):
        a[99:131,x:x+17]=rng.integers(40,180,size=(1,1,3))
        a[104:107,x+1:x+15]=(170,130,185)
    return a


def put(image,x,scale=1.,y=48):
    import cv2
    p=package()
    if scale!=1:
        p=cv2.resize(p,None,fx=scale,fy=scale)
    h,w=p.shape[:2]
    image[y:y+h,x:x+w]=p
    return x,y,w,h


def history(missed=3,step=14):
    ref=background()
    last=put(ref,128)
    visits=[(i,(128-(3-i)*step,48,20,26),.98,None,False) for i in range(4)]
    t=SimpleNamespace(blocked=False,stopped=False,samples=visits,photo=package(),
                      lost=missed,box=last)
    return t,ref,4+missed


@unittest.skipUnless(find_spec("cv2"),"OpenCV required")
class Reacquire(unittest.TestCase):
    def test_velocity_with_noise_light_and_scale(self):
        import cv2
        for gap,scale in [(1,.74),(2,.86),(3,1.16),(4,1.32)]:
            with self.subTest(gap=gap,scale=scale):
                t,ref,i=history(gap)
                current=background()
                expected=put(current,128+(gap+1)*14,scale,51)
                current=cv2.convertScaleAbs(current,alpha=.94,beta=9)
                current=cv2.GaussianBlur(current,(3,3),.45)
                noise=np.random.default_rng(15).normal(0,2,current.shape)
                current=np.clip(current.astype(float)+noise,0,255).astype(np.uint8)
                hit,tie=reacquire.recover(t,current,i,ref)
                self.assertFalse(tie)
                self.assertIsNotNone(hit)
                self.assertEqual(hit[1],expected)
                self.assertTrue(.83<=hit[0]<=1.)

    def test_stationary_lookalike_rejected_even_with_camera_jitter(self):
        t,ref,i=history()
        put(ref,182)
        for x in (182,183,184):
            with self.subTest(x=x):
                current=background()
                put(current,x)
                self.assertEqual(reacquire.recover(t,current,i,ref),(None,False))

    def test_pass_unchanged_twin_to_find_new_target(self):
        t,ref,i=history()
        put(ref,210)
        current=background()
        put(current,210)
        expected=put(current,177,1.16)
        hit,tie=reacquire.recover(t,current,i,ref)
        self.assertFalse(tie)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[1],expected)

    def test_two_new_targets_are_ambiguous(self):
        t,ref,i=history()
        current=background()
        put(current,165)
        put(current,205)
        self.assertEqual(reacquire.recover(t,current,i,ref),(None,True))

    def test_background_of_loose_seed_cannot_resolve_identical_packages(self):
        # The wide mask contains a product on its left and background on
        # its right. The empty right half cannot disambiguate the twins.
        t,ref,i=history()
        prior=background()
        put(prior,21)
        t.seed=(21,48,42,26)
        t.photo=prior[48:74,21:63].copy()
        t.samples=[(j,(b[0],48,42,26),q,None,False) for j,b,q,_,_ in t.samples]
        t.box=t.samples[-1][1]
        current=background()
        put(current,184)
        hit,tie=reacquire.recover(t,current,i,ref)
        self.assertFalse(tie)
        self.assertIsNotNone(hit)
        put(current,151,y=54)
        self.assertEqual(reacquire.recover(t,current,i,ref),(None,True))

    def test_wrong_texture_or_color(self):
        t,ref,i=history()
        for altered in (package()[::-1],package()[:,:,::-1]):
            current=background()
            current[48:74,184:204]=altered
            self.assertEqual(reacquire.recover(t,current,i,ref),(None,False))

    def test_impossible_motion_or_weak_history(self):
        t,ref,i=history()
        current=background()
        put(current,55)
        self.assertEqual(reacquire.recover(t,current,i,ref),(None,False))
        current=background()
        put(current,184)
        self.assertEqual(reacquire.recover(t,current,i),(None,False))
        self.assertEqual(reacquire.recover(t,current,i+1,ref),(None,False))
        for k,v in (("blocked",True),("stopped",True),("samples",t.samples[-1:]),
                    ("photo",np.full_like(package(),116))):
            with self.subTest(k=k):
                bad=SimpleNamespace(**{**vars(t),k:v})
                self.assertEqual(reacquire.recover(bad,current,i,ref),(None,False))
        t,ref,i=history(5)
        self.assertEqual(reacquire.recover(t,current,i,ref),(None,False))

    def test_stationary_target_cannot_teleport_to_another_shelf(self):
        t,ref,i=history(step=0)
        current=background()
        put(current,185)
        self.assertEqual(reacquire.recover(t,current,i,ref),(None,False))

    def test_visible_return_after_occlusion_without_interpolation(self):
        import cv2
        tr=item_tracks.Tracker({'A':[.05,.10,.24,.42],'B':[.68,.10,.28,.44]},
                               products=[[30/320,48/180,20/320,26/180]])
        sequence=[30]*4+[44,58,72,86,100,114,128,None,None,None,184,198,212]+[226]*6
        for i,x in enumerate(sequence):
            a=background()
            if x is not None:
                put(a,x)
            else:
                cv2.rectangle(a,(135,28),(194,88),(120,155,185),-1)
            enlarged=cv2.resize(a,(640,360),interpolation=cv2.INTER_NEAREST)
            tr.step(cv2.cvtColor(enlarged,cv2.COLOR_BGR2YUV_I420).tobytes(),i)
        [r]=tr.finish()
        self.assertEqual((r["state"],r["destination"],r["end"]),("shelf","B",4.4))
        self.assertFalse(r["verified"])
        self.assertTrue(r["review_required"])
        self.assertNotIn(2.4,[p[0] for p in r["points"]])
