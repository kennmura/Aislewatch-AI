import unittest
from .shift import varied
from .scene import scene
from .tracks import overlap

class Tests(unittest.TestCase):
    def test_contract(self):
        with self.assertRaises(ValueError): varied(10000)
        for i in range(20000,20010):
            im,l=varied(i)
            self.assertEqual(len(im),41)
            a,b=scene(i)
            self.assertEqual(l[0] is None,b[0] is None)
            if b[0]:
                self.assertGreater(overlap(l[0],b[0]),.3)
                self.assertGreater(overlap(l[-1],b[-1]),.3)
            else: self.assertFalse(any(l))
            for box in l:
                if box:
                    x,y,X,Y=box
                    self.assertTrue(0<=x<X<=320 and 0<=y<Y<=200)
