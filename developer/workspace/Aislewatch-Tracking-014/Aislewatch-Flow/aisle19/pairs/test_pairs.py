"""Engineering regression. The label-aware function is never a detector input."""
import unittest
from aisle18.measure import STUDY, read, verified


class Baseline(unittest.TestCase):
    def test_missed_joint_withdrawal(self):
        rows = read(STUDY/"compound_scores"/"windows.csv")
        self.assertEqual(len(rows), 51)
        windows = {r["case"]: r for r in rows}
        self.assertEqual(windows["M1F18"]["label"], "yes")
        for case in ("M1F18", "M1F23", "M10F18"):
            self.assertEqual(int(windows[case]["proposals"]), 0)
        table = read(STUDY/"compound_scores"/"links.csv")
        self.assertEqual(len(table), 23)
        self.assertEqual(sum(int(r["five_point"]) for r in table), 13)
        self.assertFalse(any(int(r["five_point"]) for r in table
                             if r["case"] in {"M1E08", "M1E09"}))
        data = verified(STUDY/"compound", "merl1")
        r = windows["M1F18"]
        events = [e for e in data["proposals"]
                  if float(r["start"]) <= e["seconds"] < float(r["end"])]
        self.assertEqual(len(events), 2)
        self.assertFalse(any(e["temporal"] for e in events))
