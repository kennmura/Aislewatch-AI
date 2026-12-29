import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import cv2 as cv
from .hands import (anchors,transform,square,relation,decision,crop_matrix,verify_models)


class Visibility(unittest.TestCase):
    def test_anchors(self):
        p = anchors()
        self.assertEqual(p.shape,(2016,2))
        np.testing.assert_allclose(p[[0,1,1151,1152,2015]],[[4,4],[4,4],[188,188],[8,8],[184,184]])

    def test_mapping(self):
        mat = square(np.array([408,208]),300,192)
        pts = np.array([[258.,58.],[558.,358.]])
        q = transform(pts,mat)
        np.testing.assert_allclose(q,[[0,0],[192,192]],atol=1e-5)
        np.testing.assert_allclose(transform(q,cv.invertAffineTransform(mat)),pts)

    def test_rotated_crop(self):
        for angle in range(0,360,45):
            palm = transform([[30,35],[20,25],[30,15],[40,20],[45,20],[42,38],[29,27]],
                             cv.getRotationMatrix2D((32,32),angle,1.))
            aligned = transform(palm,crop_matrix(palm))
            self.assertAlmostEqual(aligned[0,0],aligned[2,0])
            self.assertLess(aligned[2,1],aligned[0,1])
            self.assertTrue((aligned>=0).all() and (aligned<224).all())
        self.assertIsNone(crop_matrix(np.zeros((7,2))))

    def test_veto(self):
        hull = np.array([[2,2],[2,9],[9,9],[9,2]],"f")
        for item in [[4,5,8,10],[4,5,6,7],[1,1,12,12]]:
            self.assertEqual(relation(item,[hull]),"overlap")
        self.assertEqual(relation([11,10,14,15],[hull]),"other_position")
        self.assertEqual(relation([2,5,4,7],[]),"unknown")
        self.assertEqual(decision("unknown","other_position",True),"disputed")
        self.assertEqual(decision("unknown","unknown",False),"unknown")
        self.assertEqual(decision("overlap","other_position",False),"overlap")

    def test_wrong_weights(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            for key in ["palm19","hand19"]:
                (home/(key+".onnx")).write_bytes(b"incorrect")
            with self.assertRaises(ValueError):
                verify_models(home)
