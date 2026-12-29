from unittest import TestCase
import numpy as np,cv2 as cv
from .detect import candidates,extractor,predict,link
from gr28.scene import scene
from gr28.tracks import proposals
from gr28.edges import additional
class TestRegion(TestCase):
    def test_blank_tuple(self):
        class Zero:
            def detectRegions(self,c):return (),()
        blank=np.zeros((200,320,3),np.uint8)
        self.assertEqual(candidates(Zero(),blank),[])
        self.assertEqual(candidates(extractor(),blank),[])
        self.assertEqual(link([[]]*41),[])
    def test_bad_count(self):
        class Broken:
            def detectRegions(self,c):return (),([1,2,3,4],)
        with self.assertRaises(ValueError):candidates(Broken(),np.zeros((200,320,3),np.uint8))
    def test_base(self):
        f,t=scene(3)
        arms,probes=predict(f)
        self.assertEqual(arms['base'],proposals(f)+additional(f))
        self.assertEqual(len(probes['base']),41)
        self.assertTrue(all(len(r)<=32 for r in probes['mser']))
    def test_many_candidates(self):
        f=np.random.default_rng(32).integers(0,256,(200,320,3),dtype='uint8')
        self.assertLessEqual(len(candidates(extractor(),f)),32)
    def test_geometry(self):
        with self.assertRaises(ValueError):candidates(extractor(),np.zeros((320,200,3),np.uint8))
        with self.assertRaises(ValueError):predict([])
