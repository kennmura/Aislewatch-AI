"""Generated evidence only. No camera, development video or training inputs."""
from copy import deepcopy
from dataclasses import replace
from threading import Event
import unittest

from aisle18.placement.compare import A, B, BLUE, RED, bin_at, box
from . import reconcile
from .fixtures import Frame, SOURCE, SAME, SHELVES, flow, path, raw, stream, bins, pair


def review(data, samples, zones=(A,B), **kwargs):
    return reconcile(data,zones,samples,source_sha256=SOURCE,**kwargs)


class RepeatedPickup(unittest.TestCase):
    def test_reproducible_comparison(self):
        from .compare import report
        result = report()
        self.assertEqual(len(result["cases"]),20)
        self.assertEqual(result["layout_checks"],dict(seed=19027,visible=64,blocked=64))
        self.assertEqual(result["status"],"NO-GO")
        self.assertIsNone(result["commercial_metrics"])

    def test_preserve_raw_and_separate_repickup_on_any_shelf(self):
        for xs,n in ((SHELVES,15),(SAME,16)):
            for reverse in (False,True):
                for incoming in (True,False):
                    p = path(xs,reverse=reverse)
                    data = raw(flow("a",p),flow("b",p,n),incoming=["b"] if incoming else ())
                    self.assertEqual(data["retained"],["a"])
                    frozen = deepcopy(data)
                    result = review(data,stream(p))
                    self.assertEqual(data,frozen)
                    self.assertEqual(result["retained"],["a","b"])
                    link = result["fresh"]["b"]
                    self.assertEqual(link["parent"],"a")
                    self.assertNotEqual(link["previous"],link["episode"])
                    shelf = (B if reverse else A) if xs is SAME else (A if reverse else B)
                    self.assertEqual(link["source"],shelf.id)
                    self.assertLess(link["returned_at"],link["start"])
                    earlier,later = result["tracks"]
                    self.assertEqual(earlier["disputes"]+later["disputes"],[])
                    self.assertLess(earlier["points"][-1][0],later["points"][0][0])
                    self.assertEqual(len(earlier["points"])+len(later["points"]),len(p))
                    self.assertFalse(result["alerts_enabled"] or result["commercial_release"])
                    self.assertTrue(result["research_only"])
                    self.assertIsNone(result["staff"])

    def test_pre_suppression_input_and_mixed_rate_clocks(self):
        p = path()
        data = pair(p)
        data["tracks"][0]["proposal"] = 2/15
        data["tracks"][1]["proposal"] = 23/15
        self.assertEqual(review(data,stream(p))["retained"],["a","b"])
        data["tracks"].pop()
        with self.assertRaises(ValueError):
            review(data,stream(p))

    def test_two_concurrent_reversals_permutation(self):
        for color in (BLUE,RED):
            p,q = path(),path(y=.72,color=color,reverse=True)
            for switch in (False,True):
                data = raw(flow("a",p),flow("b",p,15),flow("c",q),flow("d",q,15))
                samples = [replace(f,products=f.products[::-1])
                           if (i%2==0)==switch else f for i,f in enumerate(stream(p,q))]
                result = review(data,samples)
                self.assertEqual(set(result["fresh"]),{"b","d"})
                b,d = (result["fresh"][k] for k in ("b","d"))
                self.assertNotEqual(b["product_id"],d["product_id"])
                self.assertEqual((b["parent"],d["parent"]),("a","c"))
                self.assertEqual((b["source"],d["source"]),(B.id,A.id))

    def test_blocking_one_item_alone_does_not_hide_its_peer(self):
        p,q = path(),path(y=.72,color=BLUE,reverse=True)
        samples = stream(p,q)
        samples[13] = replace(samples[13],blocked=(p[13].box,))
        data = raw(flow("a",p),flow("b",p,15),flow("c",q),flow("d",q,15))
        result = review(data,samples)
        self.assertEqual(set(result["fresh"]),{"d"})

    def test_unknown_and_blocked_coverage_or_hand(self):
        p = path()
        for index in range(18):
            for change in [{"blocked":(p[index].box,)},{"products":()},
                           {"blocked":None},{"mobile":None},
                           {"products":(replace(p[index],hand=None),)},
                           {"products":(replace(p[index],confidence=.40),)}]:
                with self.subTest(index=index,change=change):
                    samples = stream(p)
                    samples[index] = replace(samples[index],**change)
                    self.assertEqual(review(pair(p),samples)["retained"],["a"])

    def test_no_release_no_rest_or_wrong_product(self):
        p = path()
        # At .78 the hand is already in B. A release on the next frame is
        # valid. At .66 the hand is still outside B, so it cannot prove entry.
        entered = path(held=set(range(7)) | set(range(14,21)))
        self.assertEqual(review(pair(entered),stream(entered))["retained"],["a","b"])
        cases = (
            path(held=set(range(21))),
            path(held=set(range(8)) | set(range(12,21))),
            path(held=set(range(6)) | set(range(14,21))),
            p[:13]+(replace(p[13],box=box(.91)),)+p[14:],
            p[:14]+tuple(replace(o,appearance=BLUE) for o in p[14:]),
            p[:14]+(replace(p[14],box=box(.91)),)+p[15:],
            p[:14]+(replace(p[14],source=A.id),)+p[15:],
        )
        for q in cases:
            with self.subTest(q=q[13]):
                self.assertEqual(review(pair(q),stream(q))["retained"],["a"])

    def test_inside_shelf_nudge_is_not_a_pickup(self):
        p = path(SHELVES[:15]+[.91,.92,.92,.91,.92])
        self.assertEqual(review(pair(p),stream(p))["retained"],["a"])

    def test_duplicate_trigger_or_conflicting_predecessors(self):
        p = path()
        for duplicate in (1,10,15,16):
            data = raw(flow("a",p),flow("b",p,15),flow("c",p,duplicate))
            self.assertEqual(review(data,stream(p))["fresh"],{})

    def test_carried_in_alone_or_suppressed_predecessor_never_recovered(self):
        p = path()
        for flows in ((flow("b",p,15),),(flow("a",p),flow("b",p,15))):
            data = raw(*flows,incoming=["a","b"])
            self.assertFalse(review(data,stream(p))["retained"])

    def test_reject_gap_drift_timing_or_disputed_choice(self):
        p = path()
        for index in (1,6,8,10,15):
            for rect in ((None,None,None,None),box(.1,.8)):
                data = pair(p)
                data["tracks"][0]["points"][index][1:] = [*rect,0 if rect[0] is None else .94]
                data = raw(*data["tracks"],incoming=["b"])
                if index==1 and rect[0] is None:
                    with self.assertRaisesRegex(ValueError,"Missing seed"):
                        review(data,stream(p))
                    continue
                self.assertEqual(review(data,stream(p))["retained"],["a"])
        data = pair(p)
        data["tracks"][1]["proposal"] = 2.0
        self.assertEqual(review(data,stream(p))["retained"],["a"])
        samples = stream(p)
        samples[14] = replace(samples[14],products=(p[14],p[14]))
        self.assertEqual(review(pair(p),samples)["retained"],["a"])

    def test_reject_drift_onto_peer_after_new_lift_restore_uncut_parent(self):
        p,q = path(),path(y=.72,color=BLUE,reverse=True)
        data = raw(flow("a",p),flow("b",p,15),flow("c",q))
        data["tracks"][2]["points"][-1][1:5] = q[-1].box
        result = review(data,stream(p,q))
        self.assertEqual(result["decisions"]["b"],"collision")
        self.assertEqual(result["tracks"][0]["points"],data["tracks"][0]["points"])

    def test_late_seed_has_to_be_observed_too(self):
        p = path()
        first,second = flow("a",p),flow("b",p,15)
        second["seed_time"] = 2.
        data = raw(first,second)
        self.assertEqual(review(data,stream(p))["retained"],["a","b"])
        for i in (18,19,20):
            samples = stream(p)
            samples[i] = replace(samples[i],blocked=None)
            self.assertEqual(review(data,samples)["retained"],["a"])

    def test_basket_and_cart_withdrawal_reopens_one_journey(self):
        for typ in ("basket","cart"):
            data,samples,zones = bins(typ)
            out = review(data,samples,zones)
            self.assertEqual(out["retained"],["a"])
            removal, = out["removals"]
            self.assertEqual((removal["flow"],removal["kind"]),("a",typ))
            self.assertLess(removal["deposited_at"],removal["reopened_at"])
            for i in (6,10,11,12,13):
                for change in (dict(blocked=None),dict(mobile=()),dict(products=()),
                               dict(mobile=(bin_at(.22,typ),)),
                               dict(products=(replace(samples[i].products[0],hand=None),))):
                    edited = samples.copy()
                    edited[i] = replace(edited[i],**change)
                    self.assertEqual(review(data,edited,zones)["removals"],[])

    def test_reject_incompatible_metadata_or_incomplete_input(self):
        p = path()
        data = pair(p)
        for overrides in (dict(source_sha256="a"*64),dict(no_seed=[1.]),
                          dict(commercial_release=True),dict(alerts_enabled=True),
                          dict(retained=["a","b"]),dict(marks={})):
            with self.assertRaises(ValueError):
                review(dict(data,**overrides),stream(p))
        for key,value in (("conflict",True),("earlier",[]),("carried_in",1)):
            altered = pair(p)
            altered["marks"]["b"][key] = value
            with self.assertRaises(ValueError):
                review(altered,stream(p))

    def test_cut_cancellation_time_and_resource_bounds(self):
        p = path()
        samples = stream(p)
        data = pair(p)
        for bad in ([], samples[:10]+samples[11:],samples[::-1],
                    [replace(samples[0],cut=True)], [Frame(-1,(),(),())]):
            with self.assertRaises(ValueError):
                review(data,bad)
        stop = Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            review(data,samples,stop=stop)
        with self.assertRaises(OverflowError):
            review(dict(data,tracks=data["tracks"]*65),samples)


if __name__=="__main__":
    unittest.main()
