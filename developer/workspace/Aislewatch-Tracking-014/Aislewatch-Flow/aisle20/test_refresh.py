import unittest
from . import refresh


class Departure(unittest.TestCase):
    def setUp(self):
        self.r=dict(item_id="r",seed_time=1.,proposal=.9,disputes=[],
             points=[[i/10,.35,.42,.4,.5,.94 if i==15 else .86] for i in range(10,40)])
        self.z=[dict(box=[0.,0.,1.,.32])]

    def test_stable(self):
        self.assertEqual(refresh.anchor(self.r,self.z)[0],1.5)
        self.assertIsNone(refresh.anchor(self.r,self.z+[dict(box=[.3,.2,.6,.7])]))

    def test_discontinuity(self):
        self.assertIsNone(refresh.anchor(dict(self.r,disputes=[1.1]),self.z))
        self.assertIsNone(refresh.anchor(dict(self.r,points=self.r["points"][1:]),self.z))
        self.assertIsNone(refresh.anchor(dict(self.r,points=self.r["points"][:3]),self.z))

    def test_coverage(self):
        row=refresh.replace(self.r,self.r["points"][4:8],1.4)
        self.assertEqual(row["points"],self.r["points"][:8])
        with self.assertRaises(ValueError):
            refresh.replace(self.r,self.r["points"][5:8],1.4)
