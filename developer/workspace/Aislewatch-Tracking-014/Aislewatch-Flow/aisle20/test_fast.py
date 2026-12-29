import unittest
from .fast import trim,same_payload


class Trim(unittest.TestCase):
    def setUp(self):
        self.row=dict(item_id="x",seed_time=4.,begin=1.,points=[
            [i/10,0,.1,.2,.3,.9] for i in range(5,50)],disputes=[])

    def test_narrow(self):
        self.assertEqual(trim(self.row,3.2)["points"][0][0],2.7)
        self.assertEqual(self.row["points"][0][0],.5)
        self.assertEqual(trim(self.row,1.),self.row)

    def test_early_termination(self):
        pts=self.row["points"][15:]
        self.assertEqual(trim(dict(self.row,points=pts),2.)["points"],pts)

    def test_invalid(self):
        for start in (0.,float("nan")):
            with self.assertRaises(ValueError):
                trim(self.row,start)
        with self.assertRaises(ValueError):
            trim(dict(self.row,points=self.row["points"][:4]),2.)

    def test_compare(self):
        a=dict(tracks=[self.row],elapsed_s=1.,peak_bytes=2)
        self.assertTrue(same_payload(a,dict(a,elapsed_s=3.,peak_bytes=9)))
        self.assertFalse(same_payload(a,dict(a,tracks=[])))
        self.assertFalse(same_payload(a,dict(a,staff=True)))
