"""Print deterministic comparisons for the embedded synthetic scripts only."""
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import platform

from .controls import FINAL, FIX, RETURN, SCAN, SCRIPTS, TYPES, UNCLEAR, VERTICALS, VOID, observation
from .supplement import compare


def report():
    root = Path(__file__).resolve().parents[2]
    files = [root / "aisle17/staff.py", root / "aisle16/placement16.py",
             *sorted((root / "aisle20/transactions").glob("*.py"))]
    fingerprints = {f.relative_to(root).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files}
    results = []
    retries = 0
    for vertical, station in product(VERTICALS, TYPES):
        row = observation(vertical, station)
        for k, script in SCRIPTS.items():
            r = compare(row, script)
            if k in UNCLEAR:
                if (r.before, r.after) != ("candidate", "unresolved"):
                    raise AssertionError(k)
            elif r.before != r.after:
                raise AssertionError(k)
            results.append(dict(vertical=vertical, station=station, script=k, **asdict(r)))
        for reversal in (VOID, RETURN):
            for order in permutations((SCAN, reversal, FIX)):
                for retry in ((), (SCAN,), (reversal,), (FIX,)):
                    r = compare(row, (*order, FINAL, *retry))
                    if (r.before, r.after, r.issue) != ("routine", "routine", None):
                        raise AssertionError("corrected transaction changed")
                    retries += 1
    changed = sum(x["before"] != x["after"] for x in results)
    return dict(kind="generated-checkout-controls", platform=platform.system(), python=platform.python_version(),
                code_sha256=fingerprints, changes=changed, unchanged=len(results)-changed,
                routine_order_and_retry_controls=retries, cases=results)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
