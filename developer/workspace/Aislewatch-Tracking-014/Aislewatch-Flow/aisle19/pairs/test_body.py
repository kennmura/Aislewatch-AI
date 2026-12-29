"""Separate cue regression on two darkly printed, coloured packages."""
import unittest
import numpy as np
from .test_appearance import C, A, B
from . import marks, joint


def scene():
    base = np.full((C.h,C.w,3),100,np.uint8)
    first = base.copy()
    first[76:112,122:142] = (180,30,30)
    first[82:96,122:142] = 156
    both = first.copy()
    both[76:112,173:193] = (30,200,30)
    both[82:96,173:193] = 156
    return base, first, both


def replay(detector):
    base, first, both = scene()
    seen = {10:detector(first,base,C)}
    for n in (30,31,32):
        seen[n] = detector(both,base,C)
    return joint(A,B,seen,C)


class DimPrint(unittest.TestCase):
    def test_old_cue_misses_both(self):
        self.assertIsNone(replay(marks))

    def test_surfaces_can_still_be_distinguished(self):
        from .body import components
        self.assertIsNotNone(replay(components))
