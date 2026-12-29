from unittest import TestCase
from .imports import legal_zones,validate_clock


class Screen(TestCase):
    def test_anomalies(self):
        t=lambda n:((i/30,1/30) for i in range(n))
        self.assertEqual(validate_clock(t(300)),10)
        self.assertEqual(validate_clock(t(1800)),60)
        for items in (t(299),t(310),t(1801),[(i/30,1/30) for i in range(300) if i!=90],
                      [(i/25,1/25) for i in range(250)],[(float("nan"),1/30)]):
            with self.assertRaises(ValueError):
                validate_clock(items)

    def test_zones(self):
        a=dict(id="a",kind="shelf",box=[0.,.05,.45,.3])
        self.assertTrue(legal_zones([a]))
        for zones in ([],[a,a],[dict(a,kind="basket")],[dict(a,box=[0,0,1,2])],
                      [dict(a,box=[0.,.1,float("nan"),.4])],[a,dict(a,id="b")]):
            with self.assertRaises(ValueError):
                legal_zones(zones)
