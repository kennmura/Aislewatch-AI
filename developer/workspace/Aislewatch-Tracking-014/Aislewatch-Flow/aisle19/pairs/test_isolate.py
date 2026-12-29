import unittest
from .test_appearance import C, A, B, motion


class Repeated(unittest.TestCase):
    def test_veto_if_near_either(self):
        from .isolate import isolated
        for s in (motion(1,.2),motion(3,.8),motion(5,.65)):
            self.assertFalse(isolated(A,B,[s],C))

    def test_no_veto_for_distant(self):
        from .isolate import isolated
        self.assertTrue(isolated(A,B,[motion(1,.95),motion(20,.5)],C))

    def test_failure_in_body_control(self):
        from .body import HERE
        from aisle18.measure import read
        metrics = read(HERE/"body_scores"/"metrics.csv")
        row, = [r for r in metrics if r["variant"]=="body_source" and r["subset"]=="pooled"]
        self.assertEqual((int(row["fp"]),int(row["five"])), (1,14))
