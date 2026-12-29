"""Private GR1 quarantine overlay. Uses the original intake checks, never authorizes a fit."""
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re

from release.intake import gate
from release.intake.gate import require

RELEASE = Path(__file__).resolve().parents[1]
MANIFEST = RELEASE / "runs" / "gr28" / "inputs.json"
AUDIT = RELEASE / "runs" / "dups28" / "audit.json"
RECORDS = AUDIT.with_name("fingerprints.json")
MANIFEST_PIN = "629cf0516282f68535895d8a048bb9c883a321ec0b6512dfecbf960758254953"
AUDIT_PIN = "83fd413fb97374a91b9948226824f533213b20ef6cb062c861f57ac298d3c970"
FAMILY = sha256(b"NVIDIA-GEAR-GR1").hexdigest()[:16]
PILOT = RELEASE.parent.joinpath(*gate.ALGORITHM.split(".")).with_suffix(".py")
RULE = "hold28-gr1-v1"


def _pinned(path, expected):
    try:
        raw = gate.read_small(path, 1024**2)
    except OSError:
        raise gate.Blocked("reconcile_hold28") from None
    require(sha256(raw).hexdigest() == expected, "reconcile_hold28")
    return raw


def _retired():
    source = json.loads(_pinned(MANIFEST, MANIFEST_PIN))
    audit = json.loads(_pinned(AUDIT, AUDIT_PIN))
    require(audit["manifest_sha256"] == MANIFEST_PIN
            and audit["history_sha256"] == gate.PIN and audit["history_n"] == 741
            and source["split"] == "development_only", "reconcile_hold28")
    # Protect against drift in the legacy checks delegated to below.
    for name in ("gate.py", "media.py"):
        _pinned(RELEASE / "intake" / name, audit["source_sha256"][name])
    _pinned(PILOT, audit["source_sha256"]["pilot_data.py"])
    records = json.loads(_pinned(RECORDS, audit["fingerprint_sha256"]))
    digests = source["sha256"]
    ids = {f"{int(k):016x}": k for k in digests}
    require(ids == audit["ids"] and len(ids) == len(set(digests.values())) == len(records) == 11,
            "reconcile_hold28")
    seen = set()
    for record in records:
        meta = record["meta"]
        token = meta["id"]
        require(token not in seen and token in ids and meta["split"] == "development_only"
                and meta["sha256"] == digests[ids[token]]
                and meta["groups"] == {"family_id": FAMILY}, "reconcile_hold28")
        seen.add(token)
    return frozenset(digests.values()), frozenset(seen)


def validate(raw):
    # Includes the signed-off 741-index and journal checks, permissions and role separation.
    rows = gate.validate(raw)
    digests, recording_ids = _retired()
    for row in rows:
        require(row["sha256"] not in digests and row["source_sha256"] not in digests,
                "retired_gr1_digest")
        require(row["family_id"] != FAMILY, "retired_gr1_family")
        require(row["parent_id"] not in recording_ids and row["video_id"] not in recording_ids,
                "retired_gr1_recording")
    return rows


def _recheck(root, raw):
    require(gate.read_small(root / "worksheet.csv", 1024**2) == raw, "worksheet_changed")
    gate.verify(raw, root)
    validate(raw)


def screen(root, *, signed=False):
    root = Path(root)
    require(re.fullmatch("aw-intake-[a-f0-9]{16}", root.name), "dedicated_root_required")
    gate.private_path(root, directory=True)
    raw = gate.read_small(root / "worksheet.csv", 1024**2)
    rows = validate(raw)
    counts = Counter(r["split"] for r in rows)
    # Also require the original public entry point and reject changes between reads.
    summary = gate.screen(root, signed=False)
    require(gate.read_small(root / "worksheet.csv", 1024**2) == raw, "worksheet_changed")
    require(summary == {"counts": dict(counts), "status": "DECLARATIONS_ONLY",
                        "media_checked": 0, "fit_authorized": False, "release": "NO-GO"},
            "legacy_screen_changed")
    summary["supplement"] = RULE
    if not signed:
        return summary

    # Run the pinned gate.screen signed steps on the very same checked worksheet bytes.
    # A second standalone gate.screen(signed=True) would reopen a mutable input by name.
    require(set(counts) == set(gate.ROLES), "missing_role")
    gate.verify(raw, root)
    paths = [(root / "assets" / (r["video_id"] + ".mp4"), r["sha256"]) for r in rows]
    for path, digest in paths:
        gate.verify_asset(path, digest)
    _recheck(root, raw)
    from release.intake.media import check_container, phase_overlap, sample
    for path, _ in paths:
        check_container(path)
    legacy = import_module(gate.ALGORITHM)
    require(Path(legacy.__file__).resolve() == PILOT, "wrong_legacy_module")
    features = []
    for path, _ in paths:
        signature = sample(path, legacy.signatures)
        for previous in features:
            require(legacy.compare(previous[0], signature[0]) is None
                    and not phase_overlap(previous[1], signature[1]), "visual_overlap")
        features.append(signature)
    for path, digest in paths:
        gate.verify_asset(path, digest)
    _recheck(root, raw)
    summary.update(status="AWAITING_HUMAN_REVIEW", media_checked=len(paths),
                   pairs_checked=len(paths) * (len(paths) - 1) // 2)
    return summary
