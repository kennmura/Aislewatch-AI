import unittest
import numpy as np
from . import symmetric as b
from . import setvote as previous


class Joint(unittest.TestCase):
    def test_families(self):
        groups=[*b.SPLITS.values(),*b.a.SPLIT.values(),*previous.SPLITS.values()]
        self.assertEqual(sum(map(len,groups)),len(set().union(*groups)))

    def test_permutation(self):
        for shift in (False,True):
            for pair in b.a.views(101005,shift):
                original,joint=b.features(pair)
                swapped,reversed_joint=b.features([pair[0],pair[1][::-1]])
                # z21 pair has directed terms, so within-frame features must be
                # inspected independently of cross-time matrix enumeration.
                np.testing.assert_array_equal(original[[1,0,3,2]],swapped)
                np.testing.assert_array_equal(joint[:,:148],reversed_joint[::-1,:148])
                np.testing.assert_array_equal(joint,reversed_joint[::-1])
                np.testing.assert_array_equal(joint,b.features([pair[0][::-1],pair[1]])[1][::-1])
                np.testing.assert_array_equal(joint,b.features([row[::-1] for row in pair])[1])
                for i in range(2):
                    same=joint[i,148:]
                    self.assertTrue(np.isfinite(same).all())

    def test_cut(self):
        votes=np.array([[[.90,.73],[.84,-.64]],[[-.80,.2],[.75,.25]]])
        cut=b.threshold(votes)
        self.assertEqual(cut,.8)
        np.testing.assert_array_equal(b.apply(votes,cut),[[[1,0],[1,0]],[[0,0],[0,0]]])
        np.testing.assert_array_equal(b.apply(-votes,cut),-b.apply(votes,cut))
        with self.assertRaises(ValueError):
            b.threshold(np.zeros((3,1,2)))
        with self.assertRaises(ValueError):
            b.apply(np.array([np.nan]),cut)

    def test_alias(self):
        n=len(b.SPLITS["diagnostic"])
        base=np.zeros((n,2),int)
        new=base.copy()
        new[0,0]=1
        self.assertFalse(b.grade(dict(z21=base,alt=new))["alt"]["rejected"])
        new[1,1]=-1
        self.assertTrue(b.grade(dict(z21=base,alt=new))["alt"]["rejected"])
        new[1]=[-1,0]
        self.assertTrue(b.grade(dict(z21=base,alt=new))["alt"]["rejected"])
        with self.assertRaises(ValueError):
            b.grade(dict(z21=base[:-1]))
