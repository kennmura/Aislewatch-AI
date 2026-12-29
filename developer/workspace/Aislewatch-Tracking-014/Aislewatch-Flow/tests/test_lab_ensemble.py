"""Engineering checks for lab-only motion review, independent of video labels."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from edge import interaction_ml as motion, lab_ensemble as lab, temporal, vision
from tools import train_ensemble as training


class LabEnsemble(unittest.TestCase):
    def test_feature_schema_and_baseline(self):
        tiles = np.random.default_rng(45).random((30, 14, 11, 12), dtype=np.float32)
        self.assertEqual(tuple(a.size for a in lab.describe(tiles)), lab.LENGTHS)
        all_views = lab.views(tiles)
        np.testing.assert_allclose(all_views[:, :sum(temporal.LENGTHS)], temporal.views(tiles))

    def test_direction_and_taper(self):
        x = np.zeros((19, 14, 11, 12), np.float32)
        x[0, 6, 5:7, 5:7] = 1.
        edge = lab.describe(x)
        x = np.roll(x, 9, axis=0)
        middle = lab.describe(x)
        x = x[:, [0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 12, 13]]
        opposite = lab.describe(x)
        self.assertGreater(middle[-1].max(), edge[-1].max())
        self.assertGreater(np.max(abs(middle[-2]-opposite[-2])), .001)

    def test_lag_does_not_wrap(self):
        x = np.zeros((19, 14, 11, 12), np.float32)
        x[-1, :, 4:6, 1:3] = 1.
        x[0, :, 4:6, 9:11] = 1.
        self.assertEqual(lab.describe(x)[-3].max(), 0)
        x = np.roll(x, 5, axis=0)
        self.assertGreater(lab.describe(x)[-3].max(), 0)

    def test_view_average(self):
        x = np.zeros((5, sum(lab.LENGTHS)))
        x[:, 0] = [2., -2., -2., -2., -2.]
        model = (np.ones(sum(lab.LENGTHS)), .1)
        self.assertAlmostEqual(lab.margin(x, model), .5)
        with self.assertRaises(ValueError):
            lab.margin(x[:4], model)
        x[4, 0] = np.nan
        with self.assertRaises(ValueError):
            lab.margin(x, model)

    def test_model_integrity(self):
        content = json.loads(lab.MODEL.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.json"
            for field, value in [("version", "wrong"), ("bias", float("nan")),
                                 ("weights", content["weights"][:-1])]:
                path.write_text(json.dumps({**content, field: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    lab.load(path)

    def test_sampler_bounds_and_static(self):
        d = lab.Review()
        with self.assertRaises(vision.VisionError):
            d.finish()
        with self.assertRaises(vision.VisionError):
            d.step(b"", motion.MAX_FRAMES)
        for n in (18, 120):
            with self.assertRaises(vision.VisionError):
                lab.views(np.zeros((n, 14, 11, 12), np.float32))
        d.tiles = [np.zeros((14, 11, 12), np.float32)] * 19
        self.assertIsNone(d.finish())
        self.assertLess(d.score, 0)

    def test_manual_review_only(self):
        d = lab.Review(model=(np.zeros(sum(lab.LENGTHS)), 1.))
        d.tiles = [np.zeros((14, 11, 12), np.float32)] * 30
        event = d.finish()
        self.assertEqual(event["kind"], "interaction_ml")
        self.assertIsNone(event["features"])
        self.assertEqual(event["offset"], 6)
        self.assertNotIn("tag_id", event)
        self.assertEqual(d.history_frames, motion.MAX_FRAMES)

    def test_nested_group_isolation(self):
        groups = np.repeat(np.arange(4), 2)
        y = np.tile([0, 1], 4)
        X = np.ones((len(y), 5, sum(lab.LENGTHS)))
        X[:, :, 0] = groups[:, None]
        seen = []

        def pilot(a, labels, weights):
            seen.append(set(a[:, 0, 0].astype(int)))
            return np.zeros(a.shape[-1]), 1.

        with patch.object(training, "linear", side_effect=pilot):
            scores = training.grouped(X, y, groups)
        np.testing.assert_array_equal(scores, np.ones_like(scores))
        for g in range(4):
            train = set(range(4)) - {g}
            models = seen[4*g:4*g+4]
            self.assertEqual(models[-1], train)
            self.assertEqual(models[:-1], [train - {h} for h in sorted(train)])

    def test_no_comparison_clips_in_fit(self):
        with self.assertRaises(ValueError):
            training.fit([], None, np.zeros(90), np.arange(90), None)


if __name__ == "__main__":
    unittest.main()
