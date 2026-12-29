from unittest import TestCase
from . import exclusive as e


class PrivateEvidence(TestCase):
    def test_no_shared_native_pixels(self):
        for seed in [72200,72218,72219]:
            trials=list(e.render(seed))
            self.assertEqual([x[1][0] if x[1] else None for x in trials],[.8,None,.8,None])
            for outer,picked,_,shape in trials:
                if picked:
                    for row,other in zip(picked[1],outer,strict=True):
                        for k in [0,1]:
                            u=e.rect(row[k],shape)
                            v=e.rect(other[1-k],shape)
                            self.assertTrue(e.disjoint(u,v))
                            self.assertEqual(u[2]-u[0],80)
                            self.assertEqual(u[3]-u[1],96)

    def test_missing_third_track(self):
        boxes,_,_,shape=next(e.render(72200))
        self.assertIsNone(e.select(boxes,shape,[[],[None],[]]))
        self.assertIsNone(e.select(boxes,shape,[[boxes[0][0]],[],[]]))
        self.assertIsNone(e.select([[a,a] for a,b in boxes],shape))

    def test_edges(self):
        self.assertTrue(e.disjoint((3,5,9,12),(9,5,17,10)))
        self.assertFalse(e.disjoint((3,5,9,12),(8,5,17,10)))
        boxes,_,_,_=next(e.render(72201))
        self.assertIsNone(e.select(boxes,(12,12)))
        with self.assertRaises(ValueError):
            e.rect([0.,-.1,.2,.3],(12,12))
        with self.assertRaises(ValueError):
            e.select(boxes[1:],(480,320))
