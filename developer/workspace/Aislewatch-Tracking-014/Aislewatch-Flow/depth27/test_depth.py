from dataclasses import replace
from unittest import TestCase
from . import study as s,depth as d


class Depth(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=s.cases()
        cls.result=s.load(s.HERE/"trial.json")

    def test_receipt(self):
        self.assertEqual(s.assess(self.result),dict(clean=7,controls=4,negative=70,
                        original_closures=70,unsupported=0,copy=7))
        self.assertFalse(self.result["release"])

    def test_true_destinations(self):
        for name in s.CORE:
            case=self.rows[name]
            self.assertEqual(s.execute(case,"clear"),s.reduce(s.prior(case)))
        event=s.execute(self.rows["different_shelf"],"clear")["flows"]["a"]["events"][0]
        self.assertEqual(event["destination"],"other")
        for name in ("moving_basket","moving_cart"):
            self.assertEqual(s.execute(self.rows[name],"moving_depth"),s.reduce(s.prior(self.rows[name])))

    def test_invalid_evidence(self):
        for reason in ("hidden","bad_rig","one_view","stale","reversed","swap","competing","no_texture"):
            with self.subTest(reason=reason):
                after=s.execute(self.rows["different_shelf"],reason)
                self.assertEqual(after["flows"]["a"]["events"],[])

    def test_contested_destination(self):
        case=self.rows["moving_basket"]
        for bad in ((0,3),(1,float("inf")),(False,3),None,(2.04,2.06)):
            tape=(replace(f,volume={"store":bad}) for f in s.images(case,"clear",6))
            out=d.screen(case,tape)
            self.assertEqual(out["flows"]["a"]["state"],"open")
            self.assertFalse(out["flows"]["a"]["events"])

    def test_withdrawal_dependency(self):
        for name in ("remove_basket","remove_cart"):
            for failure in ("middle","front","behind","edge"):
                out=s.execute(self.rows[name],failure)
                self.assertEqual(out["flows"]["a"]["events"],[])
                self.assertEqual(out["removals"],[])
            out=s.execute(self.rows[name],"withdraw_gap")
            self.assertEqual(out["flows"]["a"]["state"],"open")
            self.assertEqual([e["kind"] for e in out["flows"]["a"]["events"]],[name.split("_")[1]])
            self.assertEqual(out["removals"],[])

    def test_regrasp(self):
        out=s.execute(self.rows["return_regrasp"],"middle")
        self.assertEqual(out["recovered"],[])
        self.assertEqual(out["flows"]["b"]["reason"],"previous_withheld")
        self.assertEqual(out["flows"]["b"]["events"],[])
        later=s.execute(self.rows["return_regrasp"],"second_failure")
        self.assertEqual(later["recovered"],["b"])
        self.assertEqual(len(later["flows"]["a"]["events"]),1)
        self.assertEqual(later["flows"]["b"]["events"],[])

    def test_unknown_after_rest(self):
        after=s.execute(self.rows["different_shelf"],"lost_after")
        self.assertEqual(after["flows"]["a"]["state"],"open")
        self.assertEqual(len(after["flows"]["a"]["events"]),1)

    def test_complete_sequence(self):
        case=self.rows["same_shelf"]
        tape=s.images(case,"clear",9)
        next(tape)
        with self.assertRaises(ValueError):
            d.screen(case,tape)

    def test_identical_remains_indistinguishable(self):
        self.assertEqual(s.execute(self.rows["moving_basket"],"identical_copy"),
                         s.execute(self.rows["moving_basket"],"clear"))
