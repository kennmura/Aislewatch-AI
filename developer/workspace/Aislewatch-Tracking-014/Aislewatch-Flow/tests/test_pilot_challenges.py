"""Policy contract and state CI. These records have no camera pixels."""
from dataclasses import replace
import json
import math
import unittest

from tools import pilot_challenges as c


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=c.audit()

    def test_contract_and_context_class_order(self):
        outcomes={r["case"]:r for r in self.report["contract"]}
        for r in outcomes.values():
            self.assertEqual(r["actual"],r["expected"],r)
        for i in range(13):
            self.assertEqual(outcomes["id_"+str(i)]["actual"],{5:"basket",10:"cart",12:"cart"}.get(i,"open"))
        self.assertFalse(self.report["release_eligible"])

    def test_all_observation_sequences(self):
        for v in ("simple","temporal"):
            with self.subTest(v=v):
                data=self.report[v]
                self.assertFalse(data["failed"],data["failed"])
                self.assertEqual(data["accepted"],data["releases"])
                self.assertEqual(data["false_closures"],0)
                self.assertEqual(data["wrong_target"],0)
                self.assertEqual(data["spurious_pickups"],0)

    def test_boundaries_and_controls(self):
        for v in ("simple","temporal"):
            results={row["name"]:row["kinds"] for row in self.report[v]["rows"]}
            self.assertEqual(results["boundary_once"],["pickup","review","unresolved"])
            self.assertEqual(results["basket_withdrawal"],["pickup","basket","reopen","unresolved"])
            self.assertEqual(results["crossing_A"],["pickup","shelf"])
            self.assertEqual(results["crossing_B"],["pickup","basket"])
            for name in ("clerk_touch_only","walkby","carried_into_view","two_samples_only"):
                self.assertEqual(results[name],[])
            for name in ("release_hidden","clock_gap","crossing_lookalike","detection_gap_at_release"):
                self.assertEqual(results[name],["pickup","unresolved"])

    def test_fixture_domains_disjoint(self):
        config=json.loads((c.ROOT/"tools"/"pilot_plan.json").read_text())
        for field in ("val","calibration"):
            altered=json.loads(json.dumps(config))
            altered["fixtures"][field].append(config["fixtures"]["train"][0])
            with self.assertRaises(ValueError):
                c.check_plan(altered)
        config["test"]=["reserved"]
        with self.assertRaises(ValueError):
            c.check_plan(config)

    def test_three_observations_at_separation_threshold(self):
        episode=c.state.Episode("e","A",c.SHELVES,learned=False)
        stock=c.trajectory()[0]
        self.assertFalse(episode.update(stock))
        for i in range(1,4):
            result=episode.update(replace(stock,time=i*.1,hand=True,offset=.65,speed=.35,zone=None))
            self.assertEqual(len(result),int(i==3))
        self.assertEqual(result[0]["kind"],"pickup")

    def test_release_requires_complete_dwell(self):
        for learned in (True,False):
            path=c.trajectory(rate=10)
            e=c.state.Episode("a","A",c.SHELVES,learned=learned)
            for o in c.extend(path,4,rate=10,zone="B"):
                self.assertNotIn("shelf",[x["kind"] for x in e.update(o)])
            self.assertFalse(e.update(replace(o,time=1.399)))
            self.assertEqual(e.update(replace(o,time=1.4))[0]["destination"],"B")

    def test_non_monotonic_and_nonfinite(self):
        obs=c.trajectory()[0]
        for bad in (-.1,0.,math.nan,math.inf,-math.inf):
            e=c.state.Episode("a","A",c.SHELVES,learned=False)
            e.update(obs)
            with self.assertRaises(ValueError):
                e.update(replace(obs,time=bad))
