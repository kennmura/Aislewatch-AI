import unittest
from .graph import paths
def obj(x,c):
    return (x,40,16,16,160,c,150,.85,[x-8,32,x+8,48])
class Graph(unittest.TestCase):
    def movie(self):return [[obj(40+3*j,160),obj(199,160)] for j in range(41)]
    def test_stationary_neighbor(self):
        out=paths(self.movie())
        self.assertEqual(len(out),1)
        self.assertTrue(out[0]['complete'])
        self.assertEqual(out[0]['boxes'][-1],[152,32,168,48])
    def test_blank(self):
        self.assertFalse(paths([[] for _ in range(41)]))
    def test_break(self):
        seq=self.movie();seq[26]=[]
        self.assertFalse(paths(seq))
    def test_cross(self):
        seq=[[obj(40+3*j,160),obj(160-3*j,160)] for j in range(41)]
        self.assertFalse(paths(seq))
    def test_empty(self):
        self.assertFalse(paths([[obj(143,135)] for _ in range(41)]))
    def test_jump(self):
        self.assertFalse(paths([[obj(40,160)] if i<20 else [obj(220,160)] for i in range(41)]))
