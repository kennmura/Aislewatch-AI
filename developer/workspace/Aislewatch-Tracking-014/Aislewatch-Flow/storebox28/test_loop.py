from .test_area import source,ZONE
from .repeat import inspect,guided
import unittest
class Repeat(unittest.TestCase):
    def test_clock_new(self):
        frames=[a for t,a in source('move')][:20]
        r=inspect(((i/20,frames[i%20]) for i in range(80)),ZONE,20,4)
        self.assertEqual(r['state'],'possible_repeat')
        self.assertFalse(r['qualified'])
    def test_hidden_clock(self):
        self.assertEqual(inspect(source('overlay'),ZONE,20,4)['state'],'insufficient_visual_evidence')
    def test_partial(self):
        frames=[a for _,a in source('move')]
        frames[48:68]=frames[14:34]
        r=inspect(((i/20,a) for i,a in enumerate(frames)),ZONE,20,4)
        self.assertTrue(r['repeated'])
    def test_route(self):
        r=guided(source('move'),(.2,.2,.55,.5,.2,.75,.55,.2),20,4)
        self.assertTrue(r['unobserved'])
        self.assertFalse(r['release'])
    def test_bad_data(self):
        with self.assertRaises(ValueError):inspect([],ZONE,10,2)
        with self.assertRaises(ValueError):inspect(source('move'),ZONE,20,1)
