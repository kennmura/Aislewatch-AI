"""Minimal generated checkout record scripts for the original policy calculation."""
from dataclasses import dataclass

from aisle17.staff import Evidence, Register, assess


@dataclass(frozen=True)
class Finality:
    authorized: bool = True
    complete: bool = True


@dataclass(frozen=True)
class Line:
    key: str
    unit: str
    sku: str
    action: str
    cents: int | None = None


FINAL = Finality()
SCAN = Line("old", "unit1", "other", "sale", 100)
FIX = Line("new", "unit1", "product", "sale", 100)
VOID = Line("old", "unit1", "other", "void")
RETURN = Line("old", "unit1", "other", "return")
ORPHAN_VOID = Line("delayed", "unit1", "product", "void")
ORPHAN_RETURN = Line("delayed", "unit1", "product", "return")
MISSING_AMOUNT = Line("new", "unit1", "product", "sale")
CONFLICT = Line("old", "unit1", "product", "sale", 100)
UNCLEAR = {
    "rejected_rescan_after_finality": (SCAN, FINAL, MISSING_AMOUNT),
    "rejected_rescan_refinalized": (SCAN, MISSING_AMOUNT, FINAL),
    "conflicting_correction_refinalized": (SCAN, CONFLICT, FINAL),
    "void_without_sale": (SCAN, ORPHAN_VOID, FINAL),
    "return_without_sale": (SCAN, ORPHAN_RETURN, FINAL),
}
CONTROLS = {
    "conflicting_scan": (SCAN, FINAL),
    "exact_retry": (SCAN, FINAL, SCAN),
    "ordinary_sale": (FIX, FINAL),
    "void_rescan": (SCAN, VOID, FIX, FINAL),
    "delayed_voided_sale": (VOID, FIX, SCAN, FINAL),
    "return_rescan": (SCAN, RETURN, FIX, FINAL),
    "pending_feed": (SCAN, Finality(complete=False)),
    "unavailable_feed": (SCAN, Finality(authorized=False)),
    "two_live_lines": (SCAN, FIX, FINAL),
    "late_unfinalized_correction": (SCAN, FINAL, VOID, FIX),
}
SCRIPTS = {**UNCLEAR, **CONTROLS}
TYPES = ("self_checkout", "staffed_checkout")
VERTICALS = ("grocery", "apparel")


def observation(vertical, station):
    facts = frozenset({"visible", "linked", "scanned", "checkout_exit", "unit_bound", station})
    return Evidence("episode1", "unit1", "product", "clip1", 3., vertical, "checkout", facts, .91)


def original(row, steps):
    """Deliberately probe the old state *after* a caught error. No Queue is instantiated."""
    book = Register()
    rejected = 0
    for item in steps:
        if isinstance(item, Finality):
            book.status(authorized=item.authorized, complete=item.complete)
        else:
            try:
                book.ingest(item.key, item.unit, item.sku, item.action, item.cents)
            except (ValueError, OverflowError):
                rejected += 1
    return assess(row, book).outcome, rejected


if __name__ == "__main__":
    for k, steps in SCRIPTS.items():
        print(k, original(observation("apparel", "self_checkout"), steps))
