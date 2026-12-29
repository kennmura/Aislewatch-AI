from unittest import TestCase
import numpy as np
from . import transition as z,transition_eval as e


class Continuity(TestCase):
    def test_splits(self):
        all_seeds=[n for group in z.SPLIT.values() for n in group]
        self.assertEqual((len(all_seeds),len(set(all_seeds))),(3200,3200))

    def test_paired(self):
        for seed in (61000,61001):
            a,b,n=z.family(seed)
            self.assertTrue(np.array_equal(a[:n],b[:n]))
            self.assertFalse(np.array_equal(a[n],b[n]))
            self.assertEqual(a.shape,b.shape)
            self.assertEqual(a.shape[1],z.SIZE)
            self.assertTrue(np.array_equal(z.family(seed)[0],a))

    def test_complete(self):
        a=np.zeros((32,32,3),np.uint8)
        self.assertEqual(z.pair(a,a)[0],1.)
        for bad in (a[1:],a.astype(float),a[:,:,:2]):
            with self.assertRaises(ValueError):
                z.pair(a,bad)
        for starts in ([],[2],[0,0],[0,1]):
            with self.assertRaises(ValueError):
                z.paths({},np.zeros((1,z.SIZE)),np.asarray(starts))

    def test_veto(self):
        # A weak intermediate match survives neither endpoint averaging nor omission.
        x=np.ones((5,z.SIZE))
        x[1,0]=.3
        x[2,12]=.4
        x[3,0]=.2
        forest={str(i):np.array([[-1,-1,0,0,.6]]) for i in range(64)}
        scores=z.paths(forest,x,np.array([0,3]))
        np.testing.assert_allclose(scores["color"],[.3,.2])
        np.testing.assert_allclose(scores["aligned"],[.4,1.])
        np.testing.assert_allclose(scores["learned"],[.6,.6])

    def test_swap_last(self):
        r=dict(case="X",other="Y",first=1.1,last=1.4)
        self.assertEqual(e.requirement(r),[("X",11),("X",12),("X",13),("Y",14)])
        self.assertEqual(e.requirement(dict(r,last=1.1)),[])
