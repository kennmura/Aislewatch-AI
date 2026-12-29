from unittest import TestCase
import numpy as np
from . import contest as c
from .contest_score import checked


class Competition(TestCase):
    def test_mutual_only(self):
        for cost,expected in (([[.9,.3],[.5,.8]],1),([[0.,.3],[.4,.25]],-1),
                               ([[.9,.2],[.4,.4]],0),([[.9,.8],[.2,.7]],0)):
            self.assertEqual(c.vote(cost),expected)
            self.assertEqual(c.vote(np.array(cost)[:,::-1]),-expected)
        self.assertEqual(c.vote([[.5,.4],[.2,.3]],.55),0)
        self.assertEqual(c.vote([[.5,.2],[.2,.5]],.55),0)
        for case in ([[0,1]],[[0,1],[np.nan,0]]):
            with self.assertRaises(ValueError):
                c.vote(case)

    def test_disagree(self):
        self.assertEqual(c.combine(1,-1)["both"],0)
        self.assertEqual(c.combine(0,-1)["both"],0)
        self.assertEqual(c.combine(-1,-1)["both"],-1)

    def test_visibility(self):
        b1=[.1,.2,.2,.5]
        b2=[.7,.6,.8,.9]
        self.assertTrue(c.allowed([[b1,b2]]*3))
        self.assertFalse(c.allowed([[b1,b2]]*2+[[b1,None]]))
        self.assertFalse(c.allowed([[b1,b2]]*2+[[b1,b1]]))
        self.assertFalse(c.allowed([[b1,b2]]*2+[[b1,[.19,.29,.22,.33]]]))
        with self.assertRaises(ValueError):
            c.allowed([[b1,b2]]*2+[[b1,[-.01,.2,.4,.5]]])

    def test_generated_extent_and_counterfactual(self):
        for seed in c.SEEDS:
            modes=list(c.controls(seed))
            self.assertEqual([c.allowed(r[0]) for r in modes],[True,True,True,True,False,True])
            self.assertEqual([c.vote(c.motion(b,s)) for b,_,s in modes[:4]],[1,1,-1,1])

    def test_changed_reverse(self):
        row=dict(reason="incomplete_or_overlap",votes=c.combine(0,0),reversed=c.combine(0,0))
        self.assertEqual(checked(row,.9),row["votes"])
        with self.assertRaises(ValueError):
            checked(dict(row,reversed=c.combine(1,1)),.9)
        with self.assertRaises(ValueError):
            checked(dict(row,visual=[[0,1],[1,0]]),.9)

    def test_history_gaps(self):
        def tr(name,x,disputes):
            return dict(item_id=name,points=[[t,x,.3,x+.15,.5,.9] for t in (1.,1.1,1.2,1.3,1.4,1.5)],
                        disputes=disputes)
        rows=[tr("x",.1,[1.]),tr("y",.6,[])]
        jobs,req=c.competition(rows)
        self.assertEqual([c.allowed(a[2]) for a in jobs],[False,False,False,True,True,True])
        self.assertEqual(set(req),{36,39,42,45})
        with self.assertRaises(ValueError):
            c.competition(rows+rows)
