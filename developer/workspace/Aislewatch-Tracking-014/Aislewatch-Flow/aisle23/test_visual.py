import unittest
import numpy as np
from . import shake as s
from . import radial as a
from . import retired as r
from . import retired_score as rs


class Stability(unittest.TestCase):
    def test_camera(self):
        for mode in ("regular","cross","turn","weak"):
            images,times,boxes=s.scene(81801,mode)
            offsets=s.measure(images)
            self.assertIsNotNone(offsets)
            self.assertEqual(offsets[0],offsets[-1])
            self.assertEqual(offsets[1][0],-offsets[2][0])
            self.assertEqual(s.aligned(images,times,boxes,1)[0],1)

    def test_refuse(self):
        for mode in ("disputed","blank","skip","hidden"):
            self.assertEqual(s.aligned(*s.scene(81802,mode),1)[0],0)
        frames,clock,boxes=s.scene(81802,"cross")
        frames[-1]=np.roll(frames[-1],5,axis=1)
        self.assertIsNone(s.measure(frames))
        self.assertEqual(s.aligned(frames,clock,boxes,1),(0,"background"))

    def test_center(self):
        shape=(100,100)
        self.assertEqual(r.box32([.2,.1,.52,.42],shape),[.2,.1,.52,.42])
        self.assertIsNone(r.box32([.2,.1,.51,.42],shape))
        self.assertEqual(r.measure_pair(None,None,shape,True),(0,"unavailable"))
        self.assertEqual(r.measure_pair(None,[],shape,False),(0,"third_track"))

    def test_recovery(self):
        for visual in (-1,0,1):
            for measured in (-1,0,1):
                x=rs.compare(dict(votes=dict(visual=visual,both=0)),measured)
                self.assertEqual(x["recovery"],measured if visual==measured else 0)
                y=rs.compare(dict(votes=dict(visual=visual,both=visual)),measured)
                self.assertEqual(y["recovery"],visual)


class Representation(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(len(set().union(*a.SPLIT.values())),sum(map(len,a.SPLIT.values())))
        for group in a.SPLIT.values():
            self.assertEqual(len(group)%2,0)
            self.assertFalse(group.start%2)

    def test_ring(self):
        im=a.views(91000)[0][0][0]
        np.testing.assert_allclose(a.rings(im),a.rings(np.rot90(im)),atol=.002,rtol=0)
        with self.assertRaises(ValueError):
            a.rings(im.astype(float))
        q=a.features(a.views(91000)[0])
        self.assertEqual(q.shape,(4,37))
        np.testing.assert_array_equal(q[:,:14],[a.z.pair(x,y) for x in a.views(91000)[0][0]
                                                      for y in a.views(91000)[0][1]])

    def test_preference(self):
        q=np.array([[[.95,.21],[.19,.9]],[[.55,.6],[.85,.57]],[[.1,.1],[.1,.1]]])
        for cut in (.01,.5,.85,.99):
            want=np.array([a.c.vote(b,cut) for b in q])
            np.testing.assert_array_equal(a.vote(q,cut,0),want)
            np.testing.assert_array_equal(a.vote(q[:,:,::-1],cut,0),-want)
        self.assertEqual(int(a.vote(q[:1],.5,.9)[0]),0)
        for bad in (np.nan,-1.,1.2):
            test=q.copy()
            test[0,0,0]=bad
            with self.assertRaises(ValueError):
                a.vote(test,.5,0)

    def test_calibration(self):
        q=np.array([[[[1.,.1],[.2,.9]],[[.9,.3],[.4,.8]]],
                    [[[1.,.2],[.1,.9]],[[.1,.95],[.9,.12]]]])
        settings=a.calibrate(q)
        self.assertTrue(settings["cut"]>.2)
        self.assertTrue(settings["gap"]>0)
        self.assertTrue((a.vote(q[:,1],settings["cut"],settings["gap"])==0).all())

    def test_family(self):
        rows={k:np.array([[1,0],[0,0]]) for k in a.MODELS}
        baseline=a.findings(rows)
        self.assertTrue(all(x["reject"] for x in baseline.values()))
        rows["radial"][1]=[1,-1]
        self.assertTrue(a.findings(rows)["radial"]["reject"])
        rows["radial"][1]=[1,0]
        self.assertFalse(a.findings(rows)["radial"]["reject"])
        rows["radial"][0]=[0,0]
        self.assertTrue(a.findings(rows)["radial"]["reject"])


if __name__=="__main__":
    unittest.main()
