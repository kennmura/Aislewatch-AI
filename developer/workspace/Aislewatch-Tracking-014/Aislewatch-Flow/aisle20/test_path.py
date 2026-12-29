import unittest
from .path import chain,transition,select,METHODS


def p(t,x):
    return [t,x,.2,x+.1,.4,.95]


class Continuity(unittest.TestCase):
    def test_cherry_pick_jumps(self):
        a=[p(t,.1) for t in range(4)]
        b=[p(t,x) for t,x in enumerate([.1,.6,.7,.1])]
        for method in METHODS:
            points,_=chain([[i,j,j] for i,j in zip(a,b)],method)
            self.assertEqual(points,a)

    def test_consecutive(self):
        a=[p(t,.1) for t in range(7)]
        b=[p(t,.1+.04*t) for t in range(7)]
        points,_=chain([[i,j,j] for i,j in zip(a,b)],"agreement")
        self.assertEqual(points,b)

    def test_no_switch_without_support(self):
        self.assertFalse(transition([p(1,.1),p(1,.2)],[p(2,.02),p(2,.13)],0,1))
        self.assertTrue(transition([p(1,.1),p(1,.2)],[p(2,.02),p(2,.13)],0,0))
        self.assertTrue(transition([p(1,.1)],[p(2,.7)],0,0))

    def test_fixed_conflict(self):
        a=[p(t,.1) for t in range(6)]
        b=[p(t,.1+t*.04) for t in range(6)]
        other=[p(t,.3) for t in range(6)]
        rows=[dict(points=a,disputes=[3],item_id="a"),dict(points=other,disputes=[],item_id="b")]
        rates={r:{"a":dict(points=b)} for r in ["10","30"]}
        for mode in METHODS:
            result=select(rows,rates,mode)
            self.assertEqual(result["tracks"][0]["points"][3],a[3])
            self.assertEqual(result["tracks"][0]["disputes"],[3])
            self.assertEqual(result["tracks"][1],rows[1])
