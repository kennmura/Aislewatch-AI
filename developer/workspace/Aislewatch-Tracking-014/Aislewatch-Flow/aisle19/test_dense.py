import unittest
from . import dense


class Sampling(unittest.TestCase):
    def test_no_duplicate(self):
        row = dict(source_frame=1781,carry_frame=1787,case="item")
        points = dense.additional(row)
        self.assertEqual(points,[("item",1783),("item",1785)])

    def test_length(self):
        from aisle18 import measure as m
        all_rows = sum([m.read(m.ROOT/(k+"-items.csv")) for k in m.CASES],[])
        samples = [(row["file"],t) for row in all_rows for case,t in dense.additional(row)]
        self.assertEqual((len(samples),len(set(samples))),(90,88))

    def test_missing(self):
        row = dict(points=[[.1,.1,.1,.2,.2,.9]],disputes=[])
        box = [.1,.1,.2,.2]
        self.assertEqual(dense.obs_at(row,3,None,True),0)
        self.assertEqual(dense.obs_at(row,9,box,True),0)
        self.assertEqual(dense.obs_at(dict(row,disputes=[.1]),3,box,False),0)
        self.assertAlmostEqual(dense.obs_at(row,3,box,True),1.)

    def test_nearest_stays_local(self):
        row = dict(points=[[.1,.1,.1,.2,.2,.9],[.2,.5,.5,.6,.6,.9]],disputes=[])
        box = [.1,.1,.2,.2]
        self.assertEqual(dense.obs_at(row,6,box,True),0)
        self.assertAlmostEqual(dense.obs_at(row,6,box,False),1)
