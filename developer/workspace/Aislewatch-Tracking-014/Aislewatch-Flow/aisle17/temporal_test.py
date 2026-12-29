"""Regression fixtures for T17-1, excluded from footage scores."""
import unittest
import numpy as np

from .temporal import Surface, texture, features
from .temporal_train import families, operating_point


class Temporal(unittest.TestCase):
    def test_separate_generation_families(self):
        self.assertEqual(len(set(sum(families.values(), []))), sum(map(len, families.values())))

    def test_strict_threshold(self):
        labels = np.array([1] + [0]*20)
        scores = np.array([.96, .91] + [.1]*19)
        cutoff = operating_point(labels, scores)
        self.assertTrue(.91 < cutoff <= .96)

    def test_reach_direction(self):
        blank = np.full((40, 40, 3), 120, np.uint8)
        packet = blank.copy()
        packet[::4] = [10, 40, 220]
        a, b = texture(blank), texture(packet)
        forward = features([a], [b], .1)
        reverse = features([b], [a], .1)
        self.assertFalse(np.allclose(forward, reverse))

    def test_idle_frame(self):
        im = np.full((360, 480, 3), 130, np.uint8)
        surface = Surface(im, [(.1, .1, .9, .5)])
        self.assertEqual(surface.tips(0., im), [])
