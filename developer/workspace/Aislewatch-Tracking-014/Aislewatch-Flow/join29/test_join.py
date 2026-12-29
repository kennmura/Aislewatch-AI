import unittest
from .study import candidates,describe,choose
def make(start,end,x=0):
    return {'complete':start==0 and end==41,'boxes':[[i+x,0,i+10+x,14] if start<=i<end else None for i in range(41)]}
class Join(unittest.TestCase):
    def test_shared(self):
        paths=candidates([make(0,22),make(19,41,1)])
        self.assertEqual(len(paths),1)
        self.assertEqual(paths[0][1][22][0],23)
        self.assertEqual(len(describe(paths[0][1])),17)
    def test_disagreement(self):
        self.assertFalse(candidates([make(0,30),make(12,41,6)]))
    def test_conflict_one(self):
        alt=make(11,41)
        alt['boxes'][20]=[190,0,201,14]
        self.assertFalse(candidates([make(0,30),alt]))
    def test_partial(self):
        for k in (11,14,15,16):
            self.assertFalse(candidates([make(0,k),make(14,41)]))
    def test_nofill(self):
        alt=make(0,32)
        other=make(3,41)
        alt['boxes'][8]=other['boxes'][8]=None
        self.assertFalse(candidates([alt,other]))
    def test_single(self):
        self.assertEqual(len(candidates([make(0,41),make(0,15)])),1)
        self.assertEqual(choose({},[],False),None)
    def test_missing_is_not_complete(self):
        alt=make(0,41)
        alt['boxes'][6]=None
        with self.assertRaises((ValueError,AssertionError)):candidates([alt])
