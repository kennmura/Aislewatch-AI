import unittest
import numpy as np
from .tracks import proposals, overlap, sample, observations
from .scene import scene

class Tests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(proposals([np.zeros((200,320,3),np.uint8)]*41),[])
    def test_stationary(self):
        frame=np.zeros((200,320,3),np.uint8)
        frame[50:80,100:120]=[10,255,20]
        self.assertEqual(proposals([frame]*41),[])
    def test_gap(self):
        frames=self.example()
        frames[18][:]=0
        for p in proposals(frames):
            self.assertIsNone(p['boxes'][18])
            self.assertFalse(p['complete'])
    def example(self):
        frames=[]
        for x in range(40,163,3):
            frame=np.full((200,320,3),160,np.uint8)
            frame[50:80,x:x+20]=[25,190,60]
            frame[90:120,250:270]=[25,190,60]
            frames.append(frame)
        return frames
    def test_motion(self):
        options=proposals(self.example())
        self.assertTrue(any(t['complete'] and overlap(t['boxes'][-1],[160,50,180,80])>.8 for t in options))
    def test_times(self):
        self.assertEqual([sample(120)[j] for j in observations],[0,30,60,90,119])
    def test_missing(self):
        self.assertEqual(overlap(None,[1,2,3,4]),0)
    def test_split(self):
        self.assertFalse(np.array_equal(scene(122)[0][0],scene(10122)[0][0]))
        self.assertTrue(np.array_equal(scene(122)[0][0],scene(122)[0][0]))
