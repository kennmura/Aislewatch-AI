"""Generated movement endpoints and timing. No physical operation."""
import unittest
import numpy as np
from .flow import Flow,RATE


class FlowTests(unittest.TestCase):
    def fixture(self):
        self.base = np.full((310,510,3),55,np.uint8)
        return Flow(self.base,[(.1,.1,.90,.45)])

    def test_depart(self):
        flow = self.fixture()
        r = np.random.default_rng(1800)
        item = r.integers(50,250,(30,30,3),dtype=np.uint8)
        for j in range(25):
            m = self.base.copy()
            y = 100+j*4
            if j:
                m[y:y+30,235:265] = item
            flow.step(.5+j/RATE,m)
        events = flow.events()
        self.assertEqual(len(events),1)
        self.assertTrue(events[0]["temporal"])
        self.assertAlmostEqual(events[0]["x"],.49,delta=.04)

    def test_arrival_not_outbound(self):
        flow = self.fixture()
        r = np.random.default_rng(1800)
        item = r.integers(50,250,(30,30,3),dtype=np.uint8)
        for j in range(25):
            m = self.base.copy()
            y = 200-j*4
            if j:
                m[y:y+30,235:265] = item
            flow.step(.5+j/RATE,m)
        self.assertEqual(flow.events(),[])

    def test_no_shift(self):
        flow = self.fixture()
        for j in range(7):
            flow.step(.5+j/RATE,self.base)
        self.assertEqual(flow.events(),[])

    def test_corrupt_clock(self):
        flow = self.fixture()
        flow.step(.5,self.base)
        with self.assertRaises(ValueError):
            flow.step(.5,self.base)


if __name__=="__main__":
    unittest.main()
