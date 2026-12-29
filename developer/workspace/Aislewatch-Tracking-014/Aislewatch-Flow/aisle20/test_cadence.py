from unittest import TestCase
from .cadence import grid,clock,RATES


class SampleGrid(TestCase):
    def test_unique_physical_frames(self):
        for fps in RATES:
            timestamps=[i/fps for i in range(10*fps)]
            self.assertEqual(clock([(t,1/fps) for t in timestamps]),(fps,10))
            for stage in (10,15):
                mapping=grid(fps,10,stage)
                indices=[r[1] for r in mapping]
                self.assertEqual(len(set(indices)),len(mapping))
                self.assertTrue(all(0<=idx<len(timestamps) for idx in indices))
                self.assertTrue(all(abs(delta)<=.5/fps+1e-8 for _,_,_,delta in mapping))

    def test_tie(self):
        self.assertEqual(grid(25,10,10)[1][1],2)
        self.assertTrue(all(abs(d)<1e-7 for _,_,_,d in grid(30,10,15)))

    def test_native_representation(self):
        from unittest.mock import patch
        from threading import Event
        from . import cadence
        pts=3.6999999999999997
        values=[(i/30,None,1/30) for i in range(111)]+[(pts,None,1/30)]
        with patch.object(cadence,"frames",return_value=iter(values)):
            actual,=cadence.reader(None,Event(),[[111,111,pts,0]],30)
        self.assertEqual(actual[0],pts)

    def test_reject(self):
        pairs=[(i/25,1/25) for i in range(250)]
        for data in [pairs[:8]+pairs[9:],pairs+[(10,1/25)],pairs[:-1],pairs[1:],
                     [(0,1/10)]*100,[(float("nan"),1/25)]+pairs[1:],[]]:
            with self.assertRaises(ValueError):
                clock(data)
