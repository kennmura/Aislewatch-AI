"""Synthetic checkout controls only, with no queue and no media."""
from dataclasses import replace
from itertools import permutations, product
from unittest import TestCase

from .controls import (
    CONFLICT, CONTROLS, FINAL, FIX, MISSING_AMOUNT, ORPHAN_RETURN, ORPHAN_VOID, RETURN,
    SCAN, SCRIPTS, TYPES, UNCLEAR, VERTICALS, VOID, Line, observation, original,
)
from .supplement import compare


class Reconciliation(TestCase):
    def setUp(self):
        self.row = observation("apparel", "staffed_checkout")

    def test_incomplete_sibling_lines(self):
        for vertical, station, key in product(VERTICALS, TYPES, UNCLEAR):
            with self.subTest(vertical=vertical, station=station, case=key):
                r = compare(observation(vertical, station), UNCLEAR[key])
                self.assertEqual(r.before, "candidate")
                self.assertEqual(r.after, "unresolved")
                self.assertEqual(r.issue, "rejected_update" if r.rejected else "missing_sale")

    def test_existing_controls_unchanged(self):
        for vertical, station, key in product(VERTICALS, TYPES, CONTROLS):
            with self.subTest(vertical=vertical, station=station, case=key):
                r = compare(observation(vertical, station), CONTROLS[key])
                self.assertEqual(r.before, r.after)
                self.assertIsNone(r.issue)

    def test_ready_snapshot_not_reused_after_bad_rescan(self):
        r = compare(self.row, (SCAN, FINAL, MISSING_AMOUNT))
        self.assertEqual((r.before, r.rejected, r.after), ("candidate", 1, "unresolved"))

    def test_flag_and_exact_replay_do_not_repair_rejected_line(self):
        r = compare(self.row, (SCAN, CONFLICT, FINAL, SCAN, FINAL))
        self.assertEqual((r.before, r.rejected, r.after), ("candidate", 1, "unresolved"))

    def test_retry_corrected_sales_in_every_order(self):
        for vertical, station, reversal in product(VERTICALS, TYPES, (VOID, RETURN)):
            row = observation(vertical, station)
            for order in permutations((SCAN, reversal, FIX)):
                for retry in ((), (SCAN,), (reversal,), (FIX,)):
                    with self.subTest(order=order, retry=retry):
                        r = compare(row, (*order, FINAL, *retry))
                        self.assertEqual((r.before, r.after, r.issue), ("routine", "routine", None))

    def test_missing_sale_cannot_be_masked_by_other_unit_or_line(self):
        for orphan in (ORPHAN_VOID, ORPHAN_RETURN):
            different = Line("other", "unit2", orphan.sku, "sale", 100)
            r = compare(self.row, (SCAN, orphan, different, FINAL))
            self.assertEqual(r.issue, "missing_sale")
            self.assertEqual(r.after, "unresolved")

    def test_reversal_before_sale_reconciles_without_resurrecting_original(self):
        for orphan in (ORPHAN_VOID, ORPHAN_RETURN):
            late = replace(orphan, action="sale", cents=100)
            pending = (SCAN, orphan, FINAL)
            self.assertEqual(compare(self.row, pending).after, "unresolved")
            self.assertEqual(compare(self.row, (*pending, late)).after, "unresolved")
            r = compare(self.row, (*pending, late, FINAL))
            self.assertEqual((r.before, r.after, r.issue), ("candidate", "candidate", None))

    def test_missing_sale_on_unrelated_unit(self):
        other = replace(ORPHAN_VOID, unit="unit2")
        r = compare(self.row, (SCAN, other, FINAL))
        self.assertEqual((r.before, r.after), ("candidate", "candidate"))

    def test_do_not_promote_or_overwrite_non_candidates(self):
        for steps in SCRIPTS.values():
            for fact in ("feed_incomplete", "ordinary_carry", "reentered", "checkout_route"):
                row = replace(self.row, facts=self.row.facts | {fact})
                r = compare(row, steps)
                self.assertNotEqual(r.before, "candidate")
                self.assertEqual(r.after, r.before)

    def test_replay_scope_and_purity(self):
        script = (SCAN, FINAL, MISSING_AMOUNT)
        before = original(self.row, script)
        self.assertEqual(compare(self.row, script), compare(self.row, script))
        self.assertEqual(original(self.row, script), before)
        for bad in ([SCAN, FINAL], (SCAN, object()), ()):
            with self.assertRaises(ValueError):
                compare(self.row, bad)
        with self.assertRaises(ValueError):
            compare(replace(self.row, scenario="walkout"), script)
