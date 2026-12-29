"""Offline study invariants. No cameras, downloads or new recognition trials."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import queue_study as q


def case(handle="clipA", **updates):
    row = dict(recording=handle, rolling_cue="0", baseline_motion="0",
               geometric_wrist="0", interaction_samples="50", pose_samples="49",
               bag_samples="1")
    return {**row, **updates}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class QueueStudy(unittest.TestCase):
    def test_no_label_length_or_identifier_as_feature(self):
        original = q.measurements(case())
        changed = q.measurements(case("normal-90", acted_concealment="1", result="Miss",
                                      notes="anything", interaction_samples="100",
                                      pose_samples="98", bag_samples="2", rolling_times_s="3.8"))
        self.assertEqual(original, changed)
        self.assertEqual(original, (0, 0, 0, .98, 1))
        for update in [dict(rolling_cue="-1"), dict(interaction_samples="0"),
                       dict(pose_samples="51"), dict(bag_samples="50"),
                       dict(baseline_motion="NaN")]:
            with self.assertRaises(ValueError):
                q.measurements(case(**update))

    def test_tie_handling_is_independent_of_row_order(self):
        y = np.array([0, 1, 1, 0])
        s = np.array([.7, .7, .7, .2])
        self.assertEqual(q.intervals(s), [(1, 3), (1, 3), (1, 3), (4, 4)])
        for order in ([0, 1, 2, 3], [2, 1, 3, 0]):
            self.assertEqual(q.paired(y[order], s[order]), (2, 2, 4))
            self.assertEqual(q.budget(y[order], s[order], 2), (1, 4/3, 2))
            self.assertEqual(q.budget(y[order], s[order], 0), (0, 0, 0))
            self.assertEqual(q.stats(y[order], s[order], 2)["fp"], 1)

    def test_score_command_accepts_unlabeled_rows_and_retains_all(self):
        x = np.array([[0,0,0,1,0], [1,0,0,1,1]], dtype=float)
        model = q.fit(x, np.array([0, 1]))
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            data, weights, result = [folder / fn for fn in ("input.csv", "model.json", "ranks.csv")]
            weights.write_text(json.dumps(model), encoding="utf-8")
            q.write_csv(data, [case("a"), case("b"), case("c", bag_samples="0")])
            q.score_new(data, weights, result)
            ranks = {row["recording"]: row for row in read(result)}
            self.assertEqual(set(ranks), {"a", "b", "c"})
            self.assertEqual(set(ranks["a"]),
                             {"recording", "offline_rank_score", "rank_first", "rank_last"})
            self.assertEqual(ranks["a"]["rank_first"], ranks["b"]["rank_first"])
            self.assertEqual(ranks["a"]["rank_last"], ranks["b"]["rank_last"])
            with self.assertRaises(FileExistsError):
                q.score_new(data, weights, result)
            for invalid in [dict(version="wrong"), dict(weights=[0]), dict(intercept=float("nan")),
                            dict(scale=[-1] * 5), dict(features=list(reversed(q.FEATURES)))]:
                with self.assertRaises(ValueError):
                    q.scores(x, {**model, **invalid})

    @unittest.skipUnless(q.DATA.exists(), "The case worksheet is in the full developer bundle.")
    def test_grouped_study_replays_without_contamination(self):
        rows = q.load_rows(q.DATA, labeled=True)
        split = list(q.folds(rows))
        self.assertEqual(len(split), 5)
        np.testing.assert_array_equal(np.sum([test for _, test in split], axis=0), np.ones(len(rows)))
        for block, test in split:
            held = {int(r["recording"].split("-")[-1]) for r, t in zip(rows, test) if t}
            train = {int(r["recording"].split("-")[-1]) for r, t in zip(rows, test) if not t}
            self.assertFalse(held & train)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            totals = q.study(q.DATA, folder / "run")
            self.assertEqual([totals[0][k] for k in ("tp","fp","fn","tn")], [18,5,29,37])
            scores = read(folder / "run" / "Held-Out-Scores.csv")
            self.assertEqual(len({row["recording"] for row in scores}), 89)
            self.assertEqual(totals[0]["review_slots"], totals[1]["review_slots"])
            groups = read(folder / "run" / "Feature-Groups.csv")
            self.assertEqual(sum(int(r["unavoidable_errors"]) for r in groups), 22)
            self.assertEqual(sum(int(r["staged"]) + int(r["ordinary"]) for r in groups), 89)
            # Change two labels in one test block. Its scores must not move.
            held = split[0][1]
            for target in ("1", "0"):
                ix = next(i for i, r in enumerate(rows) if held[i] and r["acted_concealment"] == target
                          and not r.get("notes"))
                rows[ix]["acted_concealment"] = str(1 - int(target))
                rows[ix]["notes"] = "flipped"
            q.write_csv(folder / "flipped.csv", rows[::-1])
            q.study(folder / "flipped.csv", folder / "second")
            def held_scores(table):
                return {r["recording"]: r["oof_rank_score"] for r in table if r["block"] == split[0][0]}
            self.assertEqual(held_scores(scores),
                             held_scores(read(folder / "second" / "Held-Out-Scores.csv")))
