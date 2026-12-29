import unittest
from .boundary import exclusive


def route(name,seed,xs):
    return {"item_id":name,"seed_time":seed,"points":[[i,x,.1,x+.1,.2,.7] for i,x in enumerate(xs)]}


class TestExclusivity(unittest.TestCase):
    def setUp(self):
        self.old = route("a",1,[.2,.2,.2,.2,.2,.2])
        self.new = route("b",4,[.8,.2,.2,.8,.8,.2])

    def test_backward_into_claimed_track(self):
        (a,b),cuts=exclusive([self.old,self.new])
        self.assertEqual(cuts,[dict(new="b",existing=["a"],time=2,removed=3)])
        self.assertEqual(b["points"],self.new["points"][3:])
        self.assertEqual(a["points"],self.old["points"])
        self.assertEqual(a["disputes"],[5])
        self.assertEqual(b["disputes"],[5])

    def test_equal_seeds_stay_disputed(self):
        (_,b),cuts=exclusive([self.old,dict(self.new,seed_time=1)])
        self.assertEqual(cuts,[])
        self.assertEqual(b["disputes"],[1,2,5])

    def test_conflict_at_seed_is_real(self):
        (b,_),_=exclusive([dict(self.new,seed_time=2),self.old])
        self.assertEqual(b["disputes"],[2,5])

    def test_distinct_and_disjoint(self):
        (a,b),cuts=exclusive([self.old,route("b",4,[.8]*6)])
        self.assertEqual((a["disputes"],b["disputes"],cuts),([],[],[]))

    def test_no_extrapolated_priority(self):
        (_,b),cuts=exclusive([dict(self.old,seed_time=4),self.new])
        self.assertEqual(b["disputes"],[1,2,5])
        self.assertEqual(cuts,[])

    def test_malformed(self):
        for other in (dict(self.new,seed_time=7),self.old,dict(self.new,points=self.new["points"]*2)):
            with self.assertRaises(ValueError):
                exclusive([self.old,other])
