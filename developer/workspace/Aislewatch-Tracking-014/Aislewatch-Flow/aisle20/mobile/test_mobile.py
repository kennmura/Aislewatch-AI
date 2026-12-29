from dataclasses import replace
from threading import Event
import unittest

from aisle16.placement16 import Placement,_distance,_geometry,_relative
from . import review
from .compare import report
from .fixtures import SOURCE,edit,fixture


class Mobile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=report()
        cls.rows={r["name"]:r for r in cls.report["controls"]}

    def test_all_controls_reported(self):
        self.assertEqual(len(self.rows),56)
        self.assertEqual(self.report["unexpected"],[])
        self.assertEqual(self.report["totals"]["mobile"],
                         {"return":{"basket":3,"cart":3,"pending":22},
                          "withdrawal":{"reopened":2,"pending":10},
                          "unconfirmed":{"pending":16}})
        for r in self.rows.values():
            if r["mobile"]=="pending":
                self.assertEqual(r["events"],[])

    def test_motion_is_real_and_relative_rest_is_supported(self):
        for kind in ("basket","cart"):
            for scenario in ("variable_speed","reverse","approach"):
                c=fixture(kind,scenario)
                held,end=c.e.frames[5],c.e.frames[10]
                first,last=held.products[0].box,end.products[0].box
                # A reversal can return close to its starting pixel after traversing the scene.
                delta=max(_distance(_geometry(first),_geometry(f.products[0].box)) for f in c.e.frames[5:])
                self.assertGreater(delta,Placement.REST_RADIUS)
                local=_distance(_relative(first,held.mobile[0]),_relative(last,end.mobile[0]))
                self.assertAlmostEqual(local,0.)
                self.assertEqual(self.rows[c.name]["mobile"],kind)
                if scenario=="approach":
                    self.assertGreater(_geometry(last)[2],_geometry(first)[2])

    def test_front_twin_is_not_a_return(self):
        for kind in ("basket","cart"):
            yes,no=[fixture(kind,scenario) for scenario in ("variable_speed","passing_in_front")]
            self.assertEqual(yes.e.inputs(),no.e.inputs())
            self.assertEqual(yes.rig,no.rig)
            self.assertEqual(yes.measured,no.measured)
            self.assertNotEqual(yes.witness,no.witness)
            self.assertEqual(self.rows[no.name]["primary"],kind)
            self.assertEqual(self.rows[no.name]["reason"],"off_plane")
            # The projected product, not the generated name or truth, determines outcome.
            self.assertEqual(review(*replace(no,witness=yes.witness).inputs(),source_sha256=SOURCE)["state"],kind)

    def test_withdrawal_reopens_same_episode(self):
        for kind in ("basket","cart"):
            c=fixture(kind,"remove")
            result=review(*c.inputs(),source_sha256=SOURCE)
            self.assertEqual((result["state"],result["reopened"]),("open",True))
            placed,out=result["events"]
            self.assertEqual((placed["kind"],placed["seconds"],placed["confirmed_at"]),(kind,.6,1.))
            self.assertEqual((out["kind"],out["confirmed_at"]),("reopen",1.4))
            self.assertEqual((placed["destination"],placed["episode"]),(out["destination"],out["episode"]))
            self.assertIs(result["commercial_release"],False)
            self.assertIs(result["alerts_enabled"],False)
            self.assertIs(result["research_only"],True)
            self.assertIsNone(result["staff"])

    def test_unsupported_removal_is_unresolved(self):
        for kind in ("basket","cart"):
            for scenario in ("occluded_exit","missing_after_rest","missed_crossing","missed_grasp"):
                row=self.rows[kind+"_"+scenario]
                self.assertEqual(row["primary"],"reopened")
                self.assertEqual(row["mobile"],"pending")
            for scenario in ("bin_only","incomplete","hand_stays_free","carried_away","replacement","post_rest_switch"):
                self.assertEqual(self.rows[kind+"_"+scenario]["mobile"],"pending")
            changed=self.rows[kind+"_post_rest_switch"]
            self.assertEqual((changed["primary"],changed["reason"]),(kind,"identity_change"))

    def test_calibration_coverage_and_time(self):
        for suffix,reason in (("wrong_registration","bin_registration"),("malformed_width","unclear_perspective"),
                              ("perspective","unclear_perspective"),("occluded_bin","coverage"),
                              ("competing_bins","competing_bins"),("same_id_wrong_kind","changed_bin"),
                              ("clock_drift","witness_clock"),("sync_drift","clock_drift"),
                              ("missing_time","missing_samples"),("occluded_primary","coverage")):
            self.assertEqual(self.rows["cart_"+suffix]["reason"],reason)

    def test_bounded_no_fallback_and_cancellable(self):
        c=fixture("basket","variable_speed")
        for modified in (replace(c,witness=c.witness*30),replace(c,rig=None),
                         replace(c,witness=edit(c.witness,6,primary_mark=(float("nan"),0.))),
                         replace(c,witness=edit(c.witness,6,containers=None))):
            out=review(*modified.inputs(),source_sha256=SOURCE)
            self.assertFalse(out["reopened"])
            self.assertEqual(out["events"],[])
            self.assertEqual(out["state"],"open")
        self.assertEqual(review(*c.inputs(),source_sha256="0"*64)["state"],"open")
        stop=Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            review(*c.inputs(),source_sha256=SOURCE,stop=stop)


if __name__=="__main__":
    unittest.main()
