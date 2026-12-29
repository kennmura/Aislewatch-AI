import unittest
import numpy as np
from .follow import follow
from flow28.motion import query

class Tests(unittest.TestCase):
    def scene(self,mode):
        r=np.random.default_rng(411)
        image=r.integers(50,210,(21,22,3),np.uint8)
        frames=[]
        for i in range(41):
            im=np.full((200,320,3),36,np.uint8)
            x=25+2*i
            if mode!='empty' or i!=24: im[65:86,x:x+22]=image+i//3
            if mode=='copy' and i==16: im[65:86,x+24:x+46]=image+i//3
            frames.append(im)
        return frames
    def check(self,mode,end):
        r=follow(self.scene(mode),[query([25,65,47,86])],list(range(41)))
        for branch,tracks in r.items():
            self.assertEqual(tracks[0]['last'],end,branch)
            self.assertAlmostEqual(tracks[0]['observed'][-1][0],25+2*end,delta=1)
    def test_move_light(self): self.check('move',40)
    def test_visibility(self): self.check('empty',23)
    def test_same_object_twice(self): self.check('copy',15)
    def test_stationary(self):
        r=follow([self.scene('move')[0]]*41,[query([25,65,47,86])],list(range(41)))
        for track in r.values():self.assertIsNone(track[0]['track'])
