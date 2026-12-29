"""Private generated regressions for optional P28. No external sources."""
from dataclasses import replace
from threading import Event
import unittest
import numpy as np
import cv2 as cv

from .controls import by_name, tape, binding, SAMPLES, baseline
from . import inspect


class ProductWitness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)
        cls.cases=by_name()

    def replay(self,name,fault="clear"):
        case=self.cases[name]
        data=binding(case,tape(case,fault))
        result=inspect(data,case.zones,case.frames,tape(case,fault),source_sha256=data["source_sha256"])
        self.assertIsNone(result["staff"])
        self.assertFalse(result["alerts_enabled"] or result["commercial_release"])
        return result

    def test_original_failure(self):
        left,right=[self.cases[n] for n in ("different_shelf","no_observable_difference")]
        self.assertEqual(left.inputs(),right.inputs())
        for case in (left,right):
            r=baseline(*case.inputs(),source_sha256=case.data["source_sha256"])
            self.assertEqual(r["flows"]["a"]["state"],"shelf")
        self.assertEqual(self.replay(left.name)["flows"]["a"]["state"],"shelf")
        self.assertEqual(self.replay(right.name,"substitution")["flows"]["a"]["events"],[])

    def test_passive_presence_does_not_close(self):
        for name in ("held_inside","bag_on_shelf","lost_hand_en_route","occluded_predecessor",
                     "weak_at_release","missing_coverage","two_detections","competing_interior"):
            self.assertEqual(self.replay(name)["flows"]["a"]["events"],[],name)

    def test_clean_histories(self):
        for name in SAMPLES:
            with self.subTest(name=name):
                r=self.replay(name)
                kinds=[e["kind"] for e in r["flows"]["a"]["events"]]
                if name.startswith("withdraw"):
                    self.assertEqual(kinds,[self.cases[name].expected,"reopen","shelf"])
                    self.assertEqual(r["removals"],["a"])
                else:
                    self.assertEqual(kinds,[self.cases[name].expected])
                if name=="return_regrasp":
                    self.assertEqual(r["recovered"],["b"])
                    self.assertEqual(r["flows"]["b"]["state"],"shelf")

    def test_unobservable_copied_code_counterexample(self):
        # Document unresolved physical attack on the assumption of unit uniqueness.
        self.assertEqual(self.replay("same_shelf"),self.replay("same_shelf","duplicate_label"))

    def test_exclusivity_and_visibility(self):
        for fault in ("duplicate","missing","outside","tiny","carry_swap"):
            with self.subTest(fault=fault):
                r=self.replay("different_shelf",fault)
                self.assertEqual(r["flows"]["a"]["unsupported_tick"],4)
                self.assertEqual(r["flows"]["a"]["events"],[])

    def test_first_placement_survives_later_evidence_loss_but_not_current_state(self):
        for fault in ("late_change","regrasp"):
            r=self.replay("return_regrasp",fault)
            self.assertEqual(r["flows"]["b"]["events"],[])
            self.assertEqual(len(r["flows"]["a"]["events"]),1)
            if fault=="regrasp":
                self.assertEqual(r["recovered"],[])
                self.assertEqual(r["flows"]["a"]["state"],"open")
        r=self.replay("different_shelf","late_change")
        self.assertEqual(r["flows"]["a"]["state"],"open")
        self.assertEqual(len(r["flows"]["a"]["events"]),1)

    def test_withdrawal_substitution_cannot_reopen_as_observed(self):
        for name in ("withdraw_basket","withdraw_cart"):
            result=self.replay(name,"withdraw")
            self.assertEqual(result["removals"],[])
            self.assertEqual(result["flows"]["a"]["state"],"open")
            self.assertEqual(len(result["flows"]["a"]["events"]),1)

    def test_two_units_separate(self):
        for fault in ("substitution","duplicate"):
            result=self.replay("concurrent",fault)
            self.assertEqual(result["flows"]["a"]["state"],"open")
            self.assertEqual(result["flows"]["c"]["state"],"shelf")

    def test_marker_must_fit_both_observed_boxes(self):
        case=self.cases["different_shelf"]
        raw=binding(case,tape(case,"clear"))
        p=raw["tracks"][0]["points"][4]
        p[1]+=0.04
        p[3]+=0.04
        src=raw["source_sha256"]
        self.assertEqual(baseline(raw,case.zones,case.frames,source_sha256=src)["flows"]["a"]["state"],"shelf")
        decision=inspect(raw,case.zones,case.frames,tape(case,"clear"),source_sha256=src)
        self.assertEqual(decision["flows"]["a"]["reason"],"no_unique_unit")

    def test_stale_after_unknown_or_recontact(self):
        e=self.cases["different_shelf"]
        d=binding(e,tape(e,"clear"))
        for x in [None,True]:
            frames=list(e.frames)
            p=frames[-1].products[0]
            frames[-1]=replace(frames[-1],products=(replace(p,hand=x),))
            flows=inspect(d,e.zones,frames,tape(e,"clear"),source_sha256=d["source_sha256"])["flows"]
            self.assertEqual(flows["a"]["state"],"open")
            self.assertEqual(len(flows["a"]["events"]),1)

    def test_integrity_cancellation_and_limits(self):
        case=self.cases["different_shelf"]
        frames=list(tape(case,"clear"))
        data=binding(case,frames)
        def run(images,stop=None,obs=case.frames):
            return inspect(data,case.zones,obs,images,source_sha256=data["source_sha256"],stop=stop)
        for values in [frames[:-1],frames+[frames[-1]],frames[::-1],list(tape(case,"missing")),
                       [(0,np.zeros((100,100,3),np.uint8))]+frames[1:],
                       [(0,np.zeros((100,100),np.uint8))]+frames[1:]]:
            with self.assertRaises(ValueError):
                run(values)
        with self.assertRaises(OverflowError):
            run(frames,obs=case.frames*40)
        stop=Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            run(frames,stop)


if __name__=="__main__":
    unittest.main()
