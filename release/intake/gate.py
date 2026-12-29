"""Private offline screening for independent development cohorts only."""
from collections import Counter
import csv
from datetime import datetime, date, timezone
import hashlib
import importlib
import io
import os
from pathlib import Path
import re
import stat

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "excluded-sha256.txt"
PIN = "96eec0d557ea8c3697f1abd5ff6c057b54cc2ca9544a37504eaa50c769e12bde"
JOURNAL = HERE.parent / "consumed.jsonl"
JOURNAL_PIN = "0357be0adba5038bb536ca38c41b13262de14d4b4dfa3e042c26097b06c9dd0f"
DOMAIN = b"Aislewatch local development intake v1\x00"
ROLES = ("train", "val", "calibration")
GROUPS = ("store_id", "shift_id", "session_id", "camera_id", "linked_view_id",
          "parent_id", "event_group", "duplicate_group", "family_id")
DIGESTS = ("source_sha256", "sha256", "permission_sha256", "access_list_sha256",
           "clearance_sha256")
DATES = ("valid_from", "checked_on", "expires_on", "delete_by")
GRANTS = ("capture", "consent", "commercial", "training", "evaluation",
          "derivatives", "retention", "access")
FIELDS = ("video_id", "split", "vertical", "origin", *GROUPS, *DIGESTS,
          *DATES, *GRANTS, "scope", "clearance", "revoked")
ALGORITHM = "developer.workspace.Aislewatch-Tracking-014.Aislewatch-Flow.tools.pilot_data"


class Blocked(Exception):
    """Messages here are fixed codes only. Never pass input data to the caller."""


def require(condition, code):
    if not condition:
        raise Blocked(code)


def today():
    return datetime.now(timezone.utc).date()


def exclusion_index():
    require(hashlib.sha256(JOURNAL.read_bytes()).hexdigest() == JOURNAL_PIN,
            "reconcile_consumed_journal")
    raw = HISTORY.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "exclusion_index_changed")
    excluded = set(raw.decode("ascii").splitlines())
    require(len(excluded) == 741, "incomplete_exclusion_index")
    return excluded


def private_path(path, directory=False):
    # Check each component before traversing it, including Windows junctions.
    p = Path(path)
    require(p.is_absolute() and not p.drive.startswith("\\\\")
            and not str(p).startswith("//"), "local_path_required")
    current = Path(p.anchor)
    for part in p.parts[1:]:
        require(part not in (".", "..") and not part.endswith((" ", "."))
                and ":" not in part and "\\" not in part
                and not re.search(r"(?:seal|final|shadow|holdout|(?:^|[-_ ])test(?:$|[-_ ]))",
                                  part, re.I), "restricted_path")
        current /= part
        entry = current.lstat()
        require(not stat.S_ISLNK(entry.st_mode)
                and not getattr(entry, "st_file_attributes", 0) & 1024, "indirect_path")
        if current != p or directory:
            require(stat.S_ISDIR(entry.st_mode), "expected_directory")
        else:
            require(stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1, "indirect_file")
    return p


def read_small(path, limit):
    with private_path(path).open("rb") as src:
        raw = src.read(limit + 1)
    require(0 < len(raw) <= limit, "invalid_file_size")
    return raw


def validate(raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    require(tuple(next(reader, [])) == FIELDS, "worksheet_columns")
    rows = []
    names, hashes = set(), set()
    role_of = {}
    stores = {}
    excluded = exclusion_index()
    now = today()
    for values in reader:
        require(len(values) == len(FIELDS) and len(rows) < 256, "worksheet_shape")
        row = dict(zip(FIELDS, values))
        role = row["split"]
        require(role in ROLES, "prohibited_role")
        require(row["vertical"] in ("grocery", "apparel")
                and row["origin"] in ("real", "staged"), "unsupported_origin")
        for key in ("video_id", *GROUPS):
            require(re.fullmatch("[0-9a-f]{16}", row[key]) and int(row[key], 16), "opaque_id")
        for key in DIGESTS:
            require(re.fullmatch("[0-9a-f]{64}", row[key]) and int(row[key], 16), "digest_format")
        try:
            start, checked, expires, deletion = (date.fromisoformat(row[k]) for k in DATES)
        except ValueError:
            raise Blocked("invalid_date") from None
        require(all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[k]) for k in DATES)
                and start <= checked == now < deletion <= expires, "stale_permission")
        for k in GRANTS:
            expected = "no" if k == "training" and role != "train" else "yes"
            require(row[k] == expected, "missing_or_excess_permission")
        require(row["revoked"] == "no" and row["scope"] == "public_aisle_no_audio"
                and row["clearance"] == "independent_clear", "uncleared")
        require(row["video_id"] not in names and row["sha256"] not in hashes, "exact_duplicate")
        names.add(row["video_id"])
        hashes.add(row["sha256"])
        for key in ("source_sha256", "sha256"):
            digest = row[key]
            require(digest not in excluded, "excluded_digest")
            require(role_of.setdefault(("hash", digest), role) == role, "source_overlap")
            require(stores.setdefault(("hash", digest), row["store_id"]) == row["store_id"],
                    "inconsistent_site")
        for k in GROUPS:
            require(role_of.setdefault((k, row[k]), role) == role, "lineage_overlap")
        # A parent can itself appear as a listed clip, in either row order.
        for k in ("parent_id", "video_id"):
            key = ("recording", row[k])
            require(role_of.setdefault(key, role) == role, "lineage_overlap")
            require(stores.setdefault(key, row["store_id"]) == row["store_id"], "inconsistent_site")
        for k in ("shift_id", "session_id", "camera_id", "linked_view_id", "event_group",
                  "duplicate_group"):
            require(stores.setdefault((k, row[k]), row["store_id"]) == row["store_id"],
                    "inconsistent_site")
        rows.append(row)
    require(bool(rows), "no_captures")
    return rows


def verify(raw, root):
    key = os.environ.get("AISLEWATCH_INTAKE_PUBLIC_KEY", "")
    require(re.fullmatch("[0-9a-f]{64}", key) and int(key, 16), "no_trusted_key")
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    signature = read_small(root / "worksheet.sig", 64)
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(signature, DOMAIN + raw)
    except (InvalidSignature, ValueError):
        raise Blocked("bad_signature") from None


def verify_asset(path, expected):
    path = private_path(path)
    require(0 < path.stat().st_size <= 256 * 1024**2, "asset_size")
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    require(actual == expected, "asset_changed")


def screen(root, *, signed=False):
    root = Path(root)
    require(re.fullmatch("aw-intake-[a-f0-9]{16}", root.name), "dedicated_root_required")
    private_path(root, directory=True)
    raw = read_small(root / "worksheet.csv", 1024**2)
    rows = validate(raw)
    counts = Counter(r["split"] for r in rows)
    summary = {"counts": dict(counts), "status": "DECLARATIONS_ONLY", "media_checked": 0,
               "fit_authorized": False, "release": "NO-GO"}
    if not signed:
        return summary

    require(set(counts) == set(ROLES), "missing_role")
    verify(raw, root)
    paths = [(root / "assets" / (r["video_id"] + ".mp4"), r["sha256"]) for r in rows]
    for path, digest in paths:
        verify_asset(path, digest)
    from .media import check_container, phase_overlap, sample
    for path, _ in paths:
        check_container(path)
    legacy = importlib.import_module(ALGORITHM)
    features = []
    for path, _ in paths:
        signature = sample(path, legacy.signatures)
        for previous in features:
            require(legacy.compare(previous[0], signature[0]) is None
                    and not phase_overlap(previous[1], signature[1]), "visual_overlap")
        features.append(signature)
    # A read-only, access-controlled mount is still required. Recheck for accidental drift.
    for path, digest in paths:
        verify_asset(path, digest)
    require(read_small(root / "worksheet.csv", 1024**2) == raw, "worksheet_changed")
    verify(raw, root)
    validate(raw)
    summary.update(status="AWAITING_HUMAN_REVIEW", media_checked=len(paths),
                   pairs_checked=len(paths) * (len(paths) - 1) // 2)
    return summary
