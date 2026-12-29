import unittest
from fractions import Fraction
from .fraction import recognize,targets,validate


class Rates(unittest.TestCase):
    def test_exact(self):
        for base in (24,30,60):
            rate=Fraction(1000*base,1001)
            dt=1/float(rate)
            self.assertEqual(recognize([(n*dt,dt) for n in range(base*10)]),(float(rate),10))
            for stage in (10,15):
                led=targets(float(rate),10,stage)
                validate(led,[n*dt for n in range(base*10)],stage,10)
                self.assertEqual(len(led),len(set(p[1] for p in led)))

    def test_tail_and_holes(self):
        dt=1001/30000
        data=[(n*dt,dt) for n in range(1800)]
        for n in (299,301,302,1799,1800):
            with self.assertRaises(ValueError):
                recognize(data[:n])
        for seq in ([*data[:47],*data[48:301]],[(i/30,dt) for i in range(300)],data[1:301]):
            with self.assertRaises(ValueError):
                recognize(seq)

    def test_frame_mapping(self):
        timeline=[n*1001/30000 for n in range(300)]
        led=targets(30000/1001,10,10)
        led[52][1]=led[51][1]
        with self.assertRaises(ValueError):
            validate(led,timeline,10,10)
