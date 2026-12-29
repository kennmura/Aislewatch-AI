"""Run negative controls without dependence on any GR1 frames."""
import cv2 as cv
import numpy as np
import unittest
from ..motion import paired
from ..test_motion import fixture, BOX
from .paths import joined


def sample(case):
    target="clear" if case in ("stationary_finger","bright_finger","reverse","freeze","plain") else case
    frames=fixture(target)
    for f in frames:
        # Add surface detail to moving bar to observe more than two corners.
        if case!="plain":
            x=int(np.argwhere(f[80,:,1]==22)[0,0])
            for y in range(64,100,6):
                f[y:y+3,x+2:x+5]=[210,150,147]
        if case=="stationary_finger":
            f[72:82,0:87]=[44,45,46]
        if case=="bright_finger":
            f[72:82,0:87]=[226,226,227]
    if case=="freeze":
        frames=[frames[-1]]*12
    if case=="reverse":
        frames=frames[::-1]
    return frames


def check_controls():
    rows={}
    for case in ("clear","stationary_finger","bright_finger","plain","rolling","stationary","reentry",
                 "detached","hidden","uniform","second","reverse","freeze"):
        frames=sample(case)
        boxes=(BOX,BOX)
        old=paired(frames,boxes)
        v=joined(frames,boxes,old)
        rows[case]=dict(dense=old["signal"],rest=old["rest"],**v)
    return rows


class Sparse(unittest.TestCase):
    def test_occlusion(self):
        rows=check_controls()
        self.assertEqual({n for n,v in rows.items() if v["dual_guard"]},{"clear"})
        self.assertTrue(rows["bright_finger"]["guarded"])
        self.assertTrue(rows["stationary_finger"]["signal"])
        self.assertFalse(rows["plain"]["signal"])


if __name__=="__main__":
    cv.setNumThreads(1)
    for name,res in check_controls().items():
        print(name,res["views"][0],res["signal"],res["guarded"],res["dual_guard"])
