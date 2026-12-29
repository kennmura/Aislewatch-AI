import unittest
import numpy as np
from . import burst,texture


class Burst(unittest.TestCase):
    def test_groups(self):
        ids=[i for v in burst.GROUPS.values() for i in v]
        self.assertEqual(len(set(ids)),len(ids))
        self.assertFalse(set(ids).intersection(i for v in texture.GROUPS.values() for i in v))

    def test_pair_order(self):
        texture.setup()
        triple=np.array([burst.triad(51001)])
        net=texture.Encoder().eval()
        a=burst.inputs(net,triple)
        b=burst.inputs(net,triple[:,[1,0,2]])
        self.assertEqual(a.shape,(1,2,burst.COLUMNS))
        self.assertTrue(np.allclose(a[0,0],b[0,0],atol=1e-5))

    def test_distinct_frames(self):
        self.assertEqual(burst.indices(2,2.4),None)
        self.assertEqual(burst.indices(2,2.5),([20,21,22],[25,24,23]))

    def test_negative_strata(self):
        v=np.zeros((100,2))
        v[:6:2,1]=.91
        v[1:5:2,1]=.985
        cut=burst.limit(v)
        for z in (v,v[::2],v[1::2]):
            self.assertLess(np.mean(z[:,1]>=cut),.05)
