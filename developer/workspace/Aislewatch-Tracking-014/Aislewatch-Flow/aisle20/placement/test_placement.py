"""Generated P20 release observations only. No footage or staff channels."""
from copy import deepcopy
from dataclasses import replace
from threading import Event
import unittest

from . import inspect
from .fixtures import SOURCE, baseline, examples
from .compare import extra, report, summarize


class Rest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows={e.name:e for e in examples()}
        cls.proof=report()

    def run_case(self,name):
        return inspect(*self.rows[name].inputs(),source_sha256=SOURCE)

    def test_named_comparison(self):
        self.assertEqual(len(self.rows),35)
        before,after=[self.proof["totals"][m] for m in ("incumbent","strict")]
        self.assertEqual((before["correct_placement"],before["false_closure"]),(12,13))
        self.assertEqual((after["correct_placement"],after["false_closure"]),(8,1))
        self.assertEqual(after["correct_repeat"],1)
        self.assertEqual(after["correct_removal"],2)
        self.assertEqual(before["extra_repeat"]+before["extra_removal"],4)
        self.assertEqual(after["extra_repeat"]+after["extra_removal"],0)
        self.assertEqual(self.proof["layout_checks"],280)
        self.assertEqual(self.proof["disagreements"],[])

    def test_clean_placement_has_held_to_rest_timeline(self):
        for name,dest in (("different_shelf","other"),("same_shelf","original"),
                          ("moving_cart","store"),("moving_basket","store")):
            flow=self.run_case(name)["flows"]["a"]
            event,=flow["events"]
            self.assertEqual(event["destination"],dest)
            self.assertGreaterEqual(event["confirmed_at"]-event["seconds"],.4-1e-8)

    def test_one_frame_lookalike_switch(self):
        for name in ("one_frame_switch","rest_switch","replacement_in_basket","replacement_in_cart"):
            flow=self.run_case(name)["flows"]["a"]
            self.assertEqual(flow["reason"],"appearance_shift")
            self.assertEqual(flow["events"],[])
            self.assertNotEqual(baseline(self.rows[name])[0],"open")

    def test_withhold_untested_destination(self):
        for name in ("weak_at_release","occluded_predecessor","lost_hand_en_route",
                     "lost_on_release","lost_during_rest","unobserved_hand","held_inside",
                     "competing_interior","overlapping_basket","bag_on_shelf","missing_coverage",
                     "two_detections","adjacent_substitution"):
            self.assertEqual(summarize(self.run_case(name)),["open",0,0])

    def test_repeat_and_bin_removal_are_not_new_closures(self):
        result=self.run_case("return_regrasp")
        self.assertEqual(result["recovered"],["b"])
        self.assertEqual(result["flows"]["b"]["state"],"shelf")
        for name in ("switch_regrasp","changed_on_regrasp"):
            self.assertEqual(self.run_case(name)["recovered"],[])
        for typ in ("basket","cart"):
            good=self.run_case("remove_"+typ)
            self.assertEqual(good["removals"],["a"])
            self.assertEqual([e["kind"] for e in good["flows"]["a"]["events"]],[typ,"reopen","shelf"])
            self.assertEqual(self.run_case("other_removed_"+typ)["removals"],[])

    def test_extra_withdrawal_switch(self):
        for row in extra():
            observed=inspect(*row.inputs(),source_sha256=SOURCE)
            self.assertEqual(baseline(row),[row.expected,0,1])
            self.assertEqual(summarize(observed),[row.expected,0,0])
            self.assertEqual(observed["flows"]["a"]["state"],"open")
            self.assertEqual(observed["flows"]["a"]["reason"],"withdrawal_shift")

    def test_indistinguishable_cases_have_identical_inputs_and_outputs(self):
        for good,bad in (("different_shelf","no_observable_difference"),
                         ("rotation_at_release","one_frame_switch"),
                         ("legitimate_slide","adjacent_substitution"),
                         ("true_after_occlusion","occluded_predecessor"),
                         ("shelf_beside_basket","competing_interior")):
            self.assertEqual(self.rows[good].inputs(),self.rows[bad].inputs())
            self.assertNotEqual(self.rows[good].expected,self.rows[bad].expected)
            self.assertEqual(self.run_case(good),self.run_case(bad))
        self.assertEqual(self.run_case("no_observable_difference")["flows"]["a"]["state"],"shelf")

    def test_new_gap_in_independent_d18_path(self):
        raw,zones,samples=self.rows["different_shelf"].inputs()
        for i in (4,7,8,11):
            data=deepcopy(raw)
            data["tracks"][0]["points"][i][1:]=[None,None,None,None,0.]
            flow=inspect(data,zones,samples,source_sha256=SOURCE)["flows"]["a"]
            self.assertEqual(flow["reason"],"interrupted_path")

    def test_shifted_motion_time_without_contact_cannot_close(self):
        raw,zones,samples=self.rows["different_shelf"].inputs()
        data=deepcopy(raw)
        data["tracks"][0]["proposal"]=2.
        self.assertEqual(summarize(inspect(data,zones,samples,source_sha256=SOURCE)),["open",0,0])

    def test_inputs_unchanged_bounded_cancellable(self):
        args=self.rows["different_shelf"].inputs()
        before=deepcopy(args)
        decision=inspect(*args,source_sha256=SOURCE)
        self.assertEqual(before,args)
        self.assertFalse(decision["commercial_release"] or decision["alerts_enabled"])
        self.assertIsNone(decision["staff"])
        stop=Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            inspect(*args,source_sha256=SOURCE,stop=stop)
        raw,zones,frames=args
        with self.assertRaises(ValueError):
            inspect(raw,zones,frames,source_sha256="a"*64)
        for faulty in (frames[:4]+frames[5:],[replace(frames[0],cut=True)]):
            with self.assertRaises(ValueError):
                inspect(raw,zones,faulty,source_sha256=SOURCE)
        with self.assertRaises(OverflowError):
            inspect(raw,zones,[replace(frames[0],products=frames[0].products*65)],source_sha256=SOURCE)


if __name__=="__main__":
    unittest.main()
