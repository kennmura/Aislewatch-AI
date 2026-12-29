"""Procedural controls only. None are validation footage."""
import unittest

import cv2 as cv
import numpy as np

from .motion import geometry,paired,probe

BOX = [80,50,140,110]


def fixture(case="clear"):
    seq = []
    for i in range(12):
        im = np.full((160,240,3),190,np.uint8)
        offset = 3*(11-i) if case=="rolling" else 0
        for k in range(10):
            color = (36,72,54) if k%2 or case=="uniform" else (78,194,142)
            im[50:110,80+6*k+offset:86+6*k+offset] = color
        x = 122+5*i
        if case == "stationary":
            x=120
        if case == "reentry" and i >= 10:
            x=124
        if case == "detached":
            x+=44
        if case == "hidden":
            x=94+i%3
        cv.rectangle(im,(x,60),(239,100),(40+2*i,22,27),-1)
        if case == "second":
            cv.rectangle(im,(10,54),(64+2*i,92),(72,25,21),-1)
        seq.append(im)
    return seq


class Endpoint(unittest.TestCase):
    def test_clear(self):
        v = paired(fixture(),[BOX, [80,51,139,111]])
        self.assertTrue(v["signal"],v)

    def test_ambiguous(self):
        for case in ("rolling","stationary","reentry","detached","hidden","uniform","second"):
            with self.subTest(case=case):
                v = probe(fixture(case),BOX)
                self.assertFalse(v["signal"], v)
                self.assertTrue(v["reason"])

    def test_suppress_rest_only(self):
        v = probe(fixture("detached"), BOX)
        self.assertTrue(v["rest"])
        self.assertFalse(v["withdrawal"])

    def test_invalid(self):
        seq=fixture()
        for box in (None,[80,50,79,110],[1,2,3,4],[80.,50,140,110],[80,50,241,110],
                    [0,50,80,110],[True,50,140,110]):
            self.assertFalse(paired(seq,[box,BOX])["signal"])
        self.assertFalse(probe(seq[:-1],BOX)["signal"])
        self.assertFalse(probe([seq[0]]*12,BOX)["signal"])
        self.assertFalse(probe([seq[0][:,:,0]]+seq[1:],BOX)["signal"])
        self.assertFalse(probe(list(reversed(seq)), BOX)["signal"])
        self.assertFalse(paired(seq,[BOX,[30,50,90,110]])["signal"])

    def test_map_axis(self):
        self.assertTrue(geometry([201,80,230,110],240,160))
        self.assertFalse(geometry([201,80,230,110],160,240))


if __name__ == "__main__":
    unittest.main()
