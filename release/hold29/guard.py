"""Private Teleop G1 exclusion. The original hold28 module remains unchanged."""
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType

from release.hold28 import guard as prior
from release.intake import gate

REFERENCE = Path(__file__).resolve().parents[1] / "runs" / "hold29" / "inputs.json"
PIN = "72be95882d0ed8889b8035743473c27d8b7939c1b75388fcdffac59373869b38"
PRIOR_PIN = "ce702f73110698d5211e35a448051d026808e10d2cffc18c156cf12392457e45"
RULE = "hold29-teleop-g1-v1"


def token(name):
    return sha256(name.encode("ascii")).hexdigest()[:16]


def validate(raw):
    rows = prior.validate(raw)
    try:
        metadata = gate.read_small(REFERENCE, 4096)
    except OSError:
        raise gate.Blocked("reconcile_hold29") from None
    gate.require(sha256(metadata).hexdigest() == PIN, "reconcile_hold29")
    ref = json.loads(metadata)
    family, digest = ref["family"], ref["sha256"]
    gate.require(token(family) == ref["family_id"] and digest[:16] == ref["original_id"],
                 "reconcile_hold29")
    aliases = {ref["original_id"], ref["family_id"], token(family.lower()),
               token(ref["path"]), token(ref["path"].split("/")[0]),
               token("NVIDIA-GEAR-G1"), token("NVIDIA-GEAR-Teleop-G1")}
    for row in rows:
        gate.require(digest not in (row["source_sha256"], row["sha256"]),
                     "retired_teleop_g1_digest")
        gate.require(not any(row[key] in aliases for key in ("video_id", *gate.GROUPS)),
                     "retired_teleop_g1_lineage")
    return rows


def screen(root, *, signed=False):
    prior._pinned(Path(prior.__file__), PRIOR_PIN)
    # Bind the two pinned routines to a local namespace so each original validation
    # (including both signed rechecks) sees the same extended validator. No global
    # mutation, secondary read of a different worksheet, or alternate decoder.
    scope = vars(prior) | {"validate": validate}
    scope["_recheck"] = FunctionType(prior._recheck.__code__, scope)
    run = FunctionType(prior.screen.__code__, scope)
    report = run(root, signed=signed)
    gate.require(report.get("supplement") == "hold28-gr1-v1"
                 and report.get("fit_authorized") is False and report.get("release") == "NO-GO",
                 "legacy_screen_changed")
    return report | {"hold29": RULE}
