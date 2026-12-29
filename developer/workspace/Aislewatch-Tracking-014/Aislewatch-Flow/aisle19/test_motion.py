import unittest
import numpy as np
from .motion import undo,temporal,alpha
from .track import inclusive


class Motion(unittest.TestCase):
    def test_flip(self):
        p = np.array([[.1,-.4,.2,.5]])
        for k in range(4):
            for flip in (False,True):
                test = p.copy()
                for _ in range(k):
                    x,y,w,h = test[0]
                    test = np.array([[y,-x,h,w]])
                if flip:
                    test[:,0] *= -1
                np.testing.assert_allclose(undo(test,k,flip),p)

    def test_temporal(self):
        d = np.array([[0]*4,[1]*4,[2]*4,[-6]*4])
        result = temporal(d,[("a",2),("a",3),("a",5),("b",3)])
        np.testing.assert_allclose(result[:,0],[.5,.5,2,-6])
        with self.assertRaises(ValueError):
            temporal(d,[("a",1)]*4)

    def test_weight(self):
        p = np.array([[.1,-.4,.2,.5]])
        self.assertAlmostEqual(alpha(p/2,p),.5)
        self.assertEqual(alpha(p,-p),0)
        self.assertEqual(alpha(2*p,p),1)
        self.assertEqual(alpha(p,p*0),0)

    def test_prior_disputes(self):
        rows = [dict(item_id=k,disputes=[6,7],points=[[5,.2,.2,.3,.3,1.]]) for k in ("a","b")]
        self.assertEqual(inclusive(rows,rows)[1]["disputes"],[5,6,7])
        with self.assertRaises(ValueError):
            inclusive(rows,rows[::-1])
