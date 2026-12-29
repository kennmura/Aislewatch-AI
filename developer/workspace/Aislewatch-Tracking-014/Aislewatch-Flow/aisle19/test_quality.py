import unittest
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from . import quality


class LearnedChoice(unittest.TestCase):
    def test_deterministic_export(self):
        x = np.random.default_rng(0).uniform(0,1,(96,3)).astype("f")
        fit = ExtraTreesRegressor(n_estimators=64,max_depth=10,random_state=42).fit(x,x[:,0]-x[:,2])
        np.testing.assert_allclose(quality.predict(quality.export(fit),x),fit.predict(x),atol=1e-8)

    def test_never_import_a_neighbor(self):
        ids = [("a",1),("a",2),("b",2),("a",18),("c",2)]
        scores = [1,.5,.1,.8,.6]
        p = quality.averaged(scores,ids,{"a":.2,"b":.1,"c":.3})
        np.testing.assert_allclose(p,[.5,.5,.1,.5,-1])

    def test_tie_and_misses(self):
        keys = [(0,t) for t in range(20)]
        q = np.ones(20)
        cut = quality.determine([0],keys,q,q,q/2)
        self.assertEqual(cut,1.)
        score = quality.evaluate([0,1],keys,q)
        self.assertEqual(score,dict(complete=1,tracks=2,mean=.5,observations=20,missing=20))

    def test_new_families(self):
        keys = sum(quality.GROUPS.values(),[])
        previous = sum(quality.motion.GROUPS.values(),[])+sum(quality.shape.FAMILIES.values(),[])
        self.assertEqual(len(set(keys)),168)
        self.assertFalse(set(keys).intersection(previous))
