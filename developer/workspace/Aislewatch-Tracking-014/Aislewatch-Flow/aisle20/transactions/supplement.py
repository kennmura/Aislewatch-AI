"""Pure veto for a generated checkout snapshot. Does not construct a staff queue."""
from dataclasses import dataclass

from .controls import Finality, Line, original


@dataclass(frozen=True)
class Comparison:
    before: str
    after: str
    rejected: int
    issue: str | None


def compare(row, steps):
    """Compare one immutable script against the existing, unchanged policy.

    A rejected input can make even the unit binding unreliable. A full replacement
    script is necessary to clear such an error. Accepted reversals are checked only
    for the observed unit. A sale can arrive before or after its reversal.
    """
    if (row.scenario != "checkout" or type(steps) is not tuple or not steps or
            not all(type(x) in (Line, Finality) for x in steps)):
        raise ValueError("Expected a complete generated checkout script")
    before, rejected = original(row, steps)
    issue = None
    if rejected:
        issue = "rejected_update"
    else:
        sales, reversed_lines = set(), set()
        for x in steps:
            if type(x) is Line and x.unit == row.unit:
                identity = (x.key, x.unit, x.sku)
                (sales if x.action == "sale" else reversed_lines).add(identity)
        if reversed_lines - sales:
            issue = "missing_sale"
    after = "unresolved" if issue and before == "candidate" else before
    return Comparison(before, after, rejected, issue)
