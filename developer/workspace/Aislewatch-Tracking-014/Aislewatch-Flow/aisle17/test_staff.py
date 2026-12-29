"""Protocol fixtures, excluded from staff-accuracy estimates."""
import unittest
from dataclasses import replace

from .staff import (Calibration, Evidence, Label, Queue, Register, assess)

BASE = {"linked", "visible"}
SCENARIOS = {
    "concealment": {"transfer", "personal_container", "separation"},
    "walkout": {"outward_crossing", "public_exit", "reentry_cleared", "unit_bound"},
    "checkout": {"unit_bound", "checkout_exit", "scanned", "self_checkout"},
    "price": {"unit_bound", "scanned", "catalog_verified", "promotion_checked"},
    "fitting": {"public_entry", "public_exit", "inventory_audited", "inventory_difference"},
    "group": {"product_handoff", "workflow_audited", "workflow_difference"},
}


def event(scenario="concealment", **changes):
    row = Evidence("e1", "unit1", "sku-1", "clip_1", 6.,
                   "apparel", scenario, frozenset(BASE | SCENARIOS[scenario]), .92)
    return replace(row, **changes)


def ledger(price=100, *, wrong_sku=True, authorized=True, final=True):
    book = Register()
    book.ingest("line1", "unit1", "other" if wrong_sku else "sku-1", "sale", price)
    book.status(authorized=authorized, complete=final)
    return book


def calibration(scenario="concealment", n=30):
    rows = [Label("x"+str(i), "calibration", .92, i < n-2) for i in range(n)]
    return Calibration.fit("apparel", scenario, rows)


class StaffReview(unittest.TestCase):
    def test_all_six_require_corroboration(self):
        for scenario, required in SCENARIOS.items():
            case = event(scenario)
            book = ledger()
            with self.subTest(scenario=scenario):
                self.assertEqual(assess(case, book).outcome, "candidate")
                for missing in BASE | required:
                    altered = replace(case, facts=case.facts-{missing})
                    self.assertNotEqual(assess(altered, book).outcome, "candidate", missing)
                for control in ("uncertain", "hidden", "assistance", "restock",
                                "store_transfer", "shelf_return", "phone", "personal_item"):
                    altered = replace(case, facts=case.facts|{control})
                    self.assertNotEqual(assess(altered, book).outcome, "candidate", control)

    def test_private_or_unrecognized_observations_are_invalid(self):
        for unsafe in ("face", "private_interior", "name", "audio", "custom"):
            with self.assertRaises(ValueError):
                event(facts=frozenset(BASE | {unsafe}))
        for bad in ("file:///recording.mp4", "../other", "directory\\clip"):
            with self.assertRaises(ValueError):
                event(clip=bad)
        with self.assertRaises(ValueError):
            event(raw_score=float("nan"))

    def test_bag_adjustment_and_routine_return(self):
        sample = event()
        for control in ("bag_adjustment", "basket_deposit", "ordinary_carry", "checkout_route"):
            self.assertEqual(assess(replace(sample, facts=sample.facts | {control})).outcome,
                             "routine")
        self.assertEqual(assess(event(facts=frozenset({"visible"}))).outcome, "unresolved")

    def test_walkout_requires_unit_conflict_and_reentry_clearance(self):
        sample = event("walkout")
        for register in (None, Register(), ledger(authorized=False), ledger(final=False),
                         ledger(wrong_sku=False)):
            self.assertNotEqual(assess(sample, register).outcome, "candidate")
        self.assertNotEqual(assess(replace(sample, unit="different"), ledger()).outcome,
                            "candidate")
        self.assertNotEqual(assess(replace(sample, facts=sample.facts|{"reentered"}),
                                   ledger()).outcome, "candidate")

    def test_staffed_and_self_checkout_drop_duplicate_rescan_void_and_return(self):
        case = event("checkout")
        for mode in ("staffed_checkout", "self_checkout"):
            sample = replace(case, facts=(case.facts-{"self_checkout"})|{mode})
            book = ledger()
            self.assertEqual(assess(sample, book).outcome, "candidate")
            self.assertFalse(book.ingest("line1", "unit1", "other", "sale", 100))
            with self.assertRaises(ValueError):
                book.ingest("line1", "unit2", "sku-1", "sale", 100)
            book.ingest("line1", "unit1", "other", "void")
            self.assertEqual(assess(sample, book).outcome, "unresolved")
            book.ingest("line2", "unit1", "sku-1", "sale", 100)
            book.status(authorized=True, complete=True)
            self.assertEqual(assess(sample, book).outcome, "routine")
            book.ingest("line2", "unit1", "sku-1", "return")
            book.status(authorized=True, complete=True)
            self.assertNotEqual(assess(sample, book).outcome, "candidate")

    def test_delayed_line_and_duplicate_paid_binding(self):
        book = Register()
        book.ingest("k", "unit1", "other", "void")
        book.ingest("k", "unit1", "other", "sale", 200)
        book.status(authorized=True, complete=True)
        self.assertEqual(assess(event("checkout"), book).outcome, "unresolved")
        for line in ("r", "s"):
            book.ingest(line, "unit1", "other", "sale", 200)
        book.status(authorized=True, complete=True)
        self.assertEqual(assess(event("checkout"), book).outcome, "unresolved")

    def test_price_uses_approved_catalog_and_promotions(self):
        e = event("price", expected_cents=200)
        self.assertEqual(assess(e, ledger(wrong_sku=False)).outcome, "candidate")
        self.assertEqual(assess(e, ledger(200, wrong_sku=False)).outcome, "routine")
        for reason in ("promotion", "label_error"):
            self.assertNotEqual(assess(replace(e, facts=e.facts|{reason}), ledger()).outcome,
                                "candidate")

    def test_no_shadow_card_without_sufficient_matching_calibration(self):
        for models in ([], [calibration(n=4)], [calibration("group")]):
            q = Queue(models)
            self.assertEqual(q.submit(event()).outcome, "uncalibrated")
            self.assertEqual(q.cards("staff"), ())
        rows = [Label("p", "calibration", .6, True)]
        for bad in ([rows[0]]*2, [replace(rows[0], split="test")]):
            with self.assertRaises(ValueError):
                Calibration.fit("apparel", "group", bad)

    def test_queue_preserves_original_and_human_review_separately(self):
        q = Queue([calibration(), calibration("group")], partition="train")
        e = event()
        self.assertEqual(q.submit(e).outcome, "shadow")
        self.assertEqual(q.submit(e).outcome, "duplicate")
        self.assertEqual(q.submit(event("group")).outcome, "duplicate")
        card, = q.cards("staff")
        self.assertEqual((card.clip, card.seconds), (e.clip, e.seconds))
        self.assertLess(card.lower, card.score)
        self.assertGreater(card.upper, card.score)
        self.assertTrue(card.reason and card.facts)
        with self.assertRaises(PermissionError):
            q.cards("seller")
        with self.assertRaises(PermissionError):
            q.feedback("guest", "e1", "confirmed")
        with self.assertRaises(ValueError):
            q.feedback("staff", "missing", "rejected")
        q.feedback("staff", "e1", "rejected")
        q.feedback("manager", "e1", "corrected", label="routine")
        q.feedback("owner", "q1", "quiet")
        q.feedback("staff", "m1", "missed")
        self.assertEqual(len(q.history("owner")), 4)
        self.assertEqual(q.cards("manager"), (card,))
        self.assertEqual(q.training("owner", "v1", permitted=set()), ())
        self.assertEqual(len(q.training("owner", "v1", permitted={"q1", "e1"})), 2)
        with self.assertRaises(PermissionError):
            q.training("staff", "v1", permitted={"e1"})

    def test_no_training_from_protected_or_untagged_queues(self):
        for split in ("development", "calibration", "shadow", "test"):
            q = Queue(partition=split)
            q.feedback("staff", "q1", "quiet")
            self.assertEqual(q.training("owner", "v1", permitted={"q1"}), ())

    def test_resolved_or_reviewed_card_leaves_worklist_but_stays_in_history(self):
        for resolution in ("shelf_return", "reviewed"):
            q = Queue([calibration()])
            row = event()
            q.submit(row)
            self.assertEqual(len(q.pending("staff")), 1)
            if resolution == "reviewed":
                q.feedback("staff", "e1", "rejected")
            else:
                q.submit(replace(row, facts=row.facts|{resolution}))
            self.assertEqual(q.pending("staff"), ())
            self.assertEqual(len(q.cards("staff")), 1)

    def test_reject_implicit_permission_and_single_class_calibration(self):
        labels = [Label(f"row{i}", "calibration", .9, True) for i in range(30)]
        q = Queue([Calibration.fit("apparel", "concealment", labels)], partition="train")
        self.assertEqual(q.submit(event()).outcome, "uncalibrated")
        q.feedback("manager", "e1", "quiet")
        with self.assertRaises(ValueError):
            q.training("owner", "v1", permitted="ee12")
