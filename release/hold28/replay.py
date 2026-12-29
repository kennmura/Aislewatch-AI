"""Metadata-only reproducible control. No keys, signatures, media or grants."""
import csv
from datetime import timedelta
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from release.intake import gate

RELEASE = Path(__file__).resolve().parents[1]
RUN = RELEASE / "runs" / "hold28"
MANIFEST = RELEASE / "runs" / "gr28" / "inputs.json"
FAMILY = "f22bcb50decd6178"  # Published dups28 numerical audit token.


def fixture(split="train"):
    token = f"{0xabc000 + gate.ROLES.index(split):016x}"
    digest = token * 4
    now = gate.today()
    expiry = now + timedelta(days=1)
    row = dict.fromkeys(("video_id", *gate.GROUPS), token)
    row.update(dict.fromkeys(gate.DIGESTS, digest))
    row.update(dict.fromkeys(gate.GRANTS, "yes"))
    row.update(split=split, origin="staged", vertical="grocery",
               valid_from=str(now), checked_on=str(now), expires_on=str(expiry),
               delete_by=str(expiry), training="yes" if split == "train" else "no",
               scope="public_aisle_no_audio", clearance="independent_clear", revoked="no")
    return row


def worksheet(*rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=gate.FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def challenges():
    clips = json.loads(MANIFEST.read_bytes())["sha256"]
    for clip, digest in clips.items():
        token = f"{int(clip):016x}"
        for field, value in (("source_sha256", digest), ("sha256", digest),
                             ("video_id", token), ("parent_id", token)):
            yield field, fixture() | {field: value}
    yield "family_id", fixture() | {"family_id": FAMILY}


def cli(root, mode):
    env = os.environ.copy()
    env.pop("AISLEWATCH_INTAKE_PUBLIC_KEY", None)
    p = subprocess.run([sys.executable, "-B", "-m", "release.hold28", mode, str(root)],
                       cwd=RELEASE.parent, capture_output=True, timeout=15, env=env)
    if p.stderr or str(root).encode() in p.stdout:
        raise RuntimeError("unexpected_diagnostics")
    return p.returncode, json.loads(p.stdout)


def legacy():
    counts = {}
    for field, row in challenges():
        if gate.validate(worksheet(row)) != [row]:
            raise RuntimeError("unexpected_legacy_behavior")
        counts[field] = counts.get(field, 0) + 1
    print(json.dumps({"legacy_accepted_metadata": counts, "media_checked": 0,
                      "historical_index": len(gate.exclusion_index())}, sort_keys=True))


def replay():
    from .guard import validate
    counts = {}
    for field, row in challenges():
        try:
            validate(worksheet(row))
        except gate.Blocked as err:
            if str(err) not in ("retired_gr1_digest", "retired_gr1_recording", "retired_gr1_family"):
                raise
            counts[field] = counts.get(field, 0) + 1
        else:
            raise RuntimeError("accepted_retired_declaration")
    print(json.dumps({"blocked_metadata": counts}, sort_keys=True))
    with TemporaryDirectory(dir=RUN) as temporary:
        root = Path(temporary) / "aw-intake-bbbbddddaaaacccc"
        root.mkdir()
        control = [fixture(role) for role in gate.ROLES]
        for mode, rows, expected in (
            ("--declare", control, "DECLARATIONS_ONLY"),
            ("--screen", control, "no_trusted_key"),
            ("--declare", [next(challenges())[1]], "retired_gr1_digest"),
            ("--screen", [control[0], control[1], control[2] | {"family_id": FAMILY}],
             "retired_gr1_family"),
        ):
            (root / "worksheet.csv").write_bytes(worksheet(*rows))
            code, report = cli(root, mode)
            print(mode, json.dumps(report, sort_keys=True))
            if (report.get("reason", report["status"]) != expected
                    or report["fit_authorized"] is not False or report["release"] != "NO-GO"
                    or report.get("media_checked", 0) != 0
                    or code != (0 if expected == "DECLARATIONS_ONLY" else 2)):
                raise RuntimeError("unexpected_control_result")


if __name__ == "__main__":
    if sys.argv[1:] == ["--legacy"]:
        legacy()
    elif len(sys.argv) == 1:
        replay()
    else:
        raise SystemExit(2)
