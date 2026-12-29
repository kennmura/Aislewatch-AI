from unittest import TestCase
import numpy as np
from . import rig as r,scene as g,study as s,depth as d

class Alignment(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=s.cases()
        cls.out=s.load(g.HERE/"after.json")

    def test_anchor_integrity(self):
        a,b=g.background()
        self.assertEqual(r.displacement(a,a),(0,0))
        self.assertIsNone(r.displacement(a,b))
        for x,y in ((1,0),(-17,0),(0,2),(0,1)):
            self.assertEqual(r.displacement(g.shift(a,x,y),a),(x,y))
        self.assertIsNone(r.displacement(np.zeros_like(a),a))
        self.assertIsNone(r.displacement(a[1:],a))
        self.assertIsNone(r.displacement(a,a.astype(float)))

    def test_original_wrong_depth(self):
        for shift in ("right_shift","behind_shift"):
            self.assertEqual(self.out["previous"][shift],7)
            self.assertEqual(self.out["counts"][shift],0)

    def test_recovery(self):
        for name in g.CLEAN:
            self.assertEqual(self.out["exact"][name],7)
        for n in s.CORE:
            case=self.cases[n]
            before=s.reduce(s.prior(case))
            for m in ("up","down"):
                self.assertEqual(self.out["rows"][n][m],before)

    def test_no_support(self):
        for failure in g.UNSAFE:
            self.assertEqual(self.out["violations"][failure],0)
        case=self.cases["return_regrasp"]
        for bad in (None,(),(None,None),g.background()[::-1]):
            a=d.screen(case,r.checked(g.generate(case,"unchanged"),bad))
            self.assertEqual(a["recovered"],[])
            self.assertEqual(a["flows"]["a"]["state"],"open")
            self.assertEqual(a["flows"]["b"]["events"],[])

    def test_documented_limit(self):
        for n in s.CORE:
            row=self.out["rows"][n]
            self.assertEqual(row["local_only"],row["unchanged"])
        self.assertEqual(self.out["counts"]["local_only"],7)

    def test_cross_view_conflict(self):
        self.assertFalse(self.out["hardware"] or self.out["commercial_release"])
        case=self.cases["remove_cart"]
        for m in ("partial","duplicate","drift","hidden"):
            flow=d.screen(case,r.candidate(case,m))
            self.assertEqual(flow["removals"],[])
            self.assertFalse(flow["flows"]["a"]["events"])
