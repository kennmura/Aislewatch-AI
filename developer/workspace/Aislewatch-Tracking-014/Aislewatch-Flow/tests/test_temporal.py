"""Engineering tests for sequence features, fold isolation and runtime limits."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from edge import interaction_ml as motion, temporal, vision
from tools import train_temporal as training


class TemporalReview(unittest.TestCase):
    def test_endpoint_never_becomes_first_event(self):
        a = np.zeros((19, 1))
        a[-1] = 1.
        np.testing.assert_array_equal(temporal.previous(a), np.zeros_like(a))
        b = temporal.previous(a[::-1])
        self.assertEqual(b[0], 0.)
        self.assertTrue(np.all(b[1:9] == 1/8))
        self.assertTrue(np.all(b[9:] == 0.))

    def test_reversing_actions_changes_sequence_block(self):
        x = np.zeros((19, 14, 11, 12), np.float32)
        x[3:5, :, 3:6, 1:3] = 1.
        x[8:10, :, 3:6, 9:11] = 1.
        forward = temporal.describe(x)
        backward = temporal.describe(x[::-1])
        self.assertEqual(tuple(a.size for a in forward), temporal.LENGTHS)
        self.assertGreater(np.max(abs(forward[5] - backward[5])), .001)

    def test_same_legacy_features(self):
        tiles = np.random.default_rng(5).random((25, 14, 11, 12), dtype=np.float32)
        full = temporal.views(tiles)
        legacy = np.stack([np.concatenate(x) for x in motion.views(tiles)])
        np.testing.assert_allclose(full[:, :sum(motion.LENGTHS)], legacy)

    def test_model_integrity(self):
        content = json.loads(temporal.MODEL.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.json"
            for field, value in [("version", "unknown"), ("cutoff", float("nan")),
                                 ("weights", content["weights"][:-1])]:
                path.write_text(json.dumps({**content, field: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    temporal.load(path)

    def test_empty_input_and_bounds(self):
        detector = temporal.Review()
        with self.assertRaises(vision.VisionError):
            detector.finish()
        detector.tiles = [np.zeros((14, 11, 12), dtype=np.float32)] * 19
        self.assertIsNone(detector.finish())
        self.assertLess(detector.score, 0)
        with self.assertRaises(vision.VisionError):
            detector.step(b"", motion.MAX_FRAMES)
        with self.assertRaises(vision.VisionError):
            temporal.views(np.full((20,14,11,12), np.nan, dtype=np.float32))

    def test_manual_review_only(self):
        d = temporal.Review(model=(np.zeros(sum(temporal.LENGTHS)), 1., .1))
        d.tiles = [np.zeros((14,11,12), dtype=np.float32)] * 30
        event = d.finish()
        self.assertAlmostEqual(d.score, .9)
        self.assertEqual(event["kind"], "interaction_ml")
        self.assertIsNone(event["features"])
        self.assertEqual(event["offset"], 6)
        self.assertNotIn("tag_id", event)
        self.assertEqual(d.history_frames, motion.MAX_FRAMES)

    def test_mining_holds_each_group_out(self):
        groups = np.repeat(np.arange(4), 2)
        y = np.tile([0, 1], 4)
        X = np.ones((len(y), 5, sum(temporal.LENGTHS)))
        X[:, :, 0] = groups[:, None]
        seen = []

        def pilot(a, labels, weights):
            seen.append(set(a[:, 0, 0].astype(int)))
            return np.zeros(a.shape[-1]), 1.

        with patch.object(training, "linear", side_effect=pilot):
            hard = training.mine(X, y, groups)
        np.testing.assert_array_equal(hard, y == 0)
        self.assertEqual(seen, [set(range(4)) - {g} for g in range(4)])

    def test_mining_changes_fit(self):
        rng = np.random.default_rng(812)
        groups = np.repeat(np.arange(4), 4)
        labels = np.tile([0, 1, 0, 1], 4)
        X = rng.normal(size=(len(labels), 5, sum(temporal.LENGTHS)))
        (weighted, offset), hard = training.train(X, labels, groups)
        (regular, bias), _ = training.train(X, labels, groups, weighted=False)
        self.assertTrue(np.any(hard))
        self.assertFalse(np.any(hard & (labels == 1)))
        z = X[hard, 0]
        self.assertLess(np.mean(z @ weighted + offset), np.mean(z @ regular + bias))


if __name__ == "__main__":
    unittest.main()
