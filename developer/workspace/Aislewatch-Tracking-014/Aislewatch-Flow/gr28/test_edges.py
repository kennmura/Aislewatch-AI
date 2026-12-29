import unittest
import numpy as np
from .edges import additional
from .tracks import overlap

class Edges(unittest.TestCase):
    def test_no_source(self):
        self.assertEqual(additional([np.full((200,320,3),90,np.uint8)]*41),[])
    def movie(self):
        out=[]
        for x in range(50,132,2):
            a=np.full((200,320,3),130,np.uint8)
            a[40:68,x:x+25]=185
            a[90:118,240-x:265-x]=185
            out.append(a)
        return out
    def test_neutral_pair(self):
        props=additional(self.movie())
        for start,end in [(50,130),(190,110)]:
            y=40 if start==50 else 90
            self.assertTrue(any(p['complete'] and all(overlap(p['boxes'][j],[x,y,x+25,y+28])>.65 for j,x in [(0,start),(-1,end)]) for p in props))
    def test_no_filling(self):
        f=self.movie()
        f[20][:]=130
        p=additional(f)
        self.assertTrue(p)
        self.assertFalse(any(t['complete'] or t['boxes'][20] is not None for t in p))
    def test_static(self):
        self.assertEqual(additional([self.movie()[0]]*41),[])
