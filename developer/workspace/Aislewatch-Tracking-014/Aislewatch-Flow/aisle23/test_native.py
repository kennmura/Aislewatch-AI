import copy
import unittest
import numpy as np
from . import trials as t
from . import native as n


class Native(unittest.TestCase):
    def test_twins(self):
        for seed in (81103,81104):
            a=t.scene(seed,"turn")
            b=t.scene(seed,"cross")
            self.assertEqual([sorted(p) for p in a[2]],[sorted(p) for p in b[2]])
            self.assertTrue(np.array_equal(a[0][0],b[0][0]))
            self.assertFalse(np.array_equal(a[0][1],b[0][1]))
            self.assertNotEqual(a[2][-1],b[2][-1])
            self.assertEqual(t.c.vote(t.c.motion(a[2],(t.W,t.H))),-1)
            self.assertEqual(t.c.vote(t.c.motion(b[2],(t.W,t.H))),1)

    def test_assignment(self):
        for mode in t.POSITIVE:
            frames,times,boxes=t.scene(81100,mode)
            self.assertEqual(n.link(frames,times,boxes),(1,"agreed"))
            swapped=[*boxes[:2],boxes[2][::-1]]
            self.assertEqual(n.link(frames,times,swapped),(-1,"agreed"))
            self.assertEqual(n.decide(frames,times,swapped,1),(0,"disagree"))
            self.assertEqual(n.decide(frames,times,boxes,0),(0,"appearance"))
            with self.assertRaises(ValueError):
                n.decide(frames,times,boxes,True)

    def test_invalid(self):
        for mode in ("hidden","skip","repeat","missing"):
            self.assertEqual(n.link(*t.scene(81105,mode))[0],0)
        frames,times,boxes=t.scene(81105,"turn")
        for change in (1/29,1/31,0.,float("nan"),False,None):
            self.assertEqual(n.link(frames,[0.,change,*times[2:]],boxes),(0,"clock"))
        for bad in (None,np.zeros((1,1)),frames[0].astype(float),frames[0][:,:,:2]):
            self.assertEqual(n.link([frames[0],bad,*frames[2:]],times,boxes),(0,"image"))
        dup=copy.deepcopy(boxes)
        dup[2][1]=dup[2][0]
        self.assertEqual(n.link(frames,times,dup),(0,"box"))
        small=copy.deepcopy(boxes)
        small[2][0][2]-=.01
        self.assertEqual(n.link(frames,times,small),(0,"scale"))

    def test_intermediate_occlusion(self):
        frames,times,boxes=t.scene(81109,"cross")
        for idx in (1,2):
            damaged=frames.copy()
            damaged[idx]=np.full_like(frames[0],30)
            self.assertEqual(n.decide(damaged,times,boxes,1)[0],0)
        self.assertEqual(n.move(np.full_like(frames[0],44),frames[1],(100,80)),None)

    def test_reconcile(self):
        with self.assertRaises(ValueError):
            t.summary([],range(81100,81101),t.MODES,t.POSITIVE)
        row=dict(seed=1,case="turn",baseline=1,proposed=1,reverse=1,visual=1,reason="agreed")
        with self.assertRaises(ValueError):
            t.summary([row],[1],["turn"],["turn"])
        self.assertEqual(t.summary([dict(row,proposed=0,reverse=0)],[1],["turn"],["turn"])["reject_on"],["turn"])


if __name__=="__main__":
    unittest.main()
