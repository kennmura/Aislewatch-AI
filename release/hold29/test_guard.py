"""Generated metadata controls. No files outside the private scratch area."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from release.hold28.replay import challenges, fixture, worksheet
from .guard import REFERENCE, RULE, gate, prior, screen, validate


class Exclusion(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=REFERENCE.parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "aw-intake-abcdef1234567890"
        self.root.mkdir()
        self.rows = [fixture(role) for role in gate.ROLES]
        self.sheet = self.root / "worksheet.csv"
        self.sheet.write_bytes(worksheet(*self.rows))
        self.ref = json.loads(REFERENCE.read_bytes())

    def test_legacy_gap_rejected_before_key_or_asset_access(self):
        ref = self.ref
        cases = (("sha256", ref["sha256"]), ("source_sha256", ref["sha256"]),
                 ("parent_id", ref["original_id"]), ("video_id", ref["original_id"]),
                 ("family_id", ref["family_id"]))
        original = prior.validate
        with patch.object(gate, "verify") as verify, patch.object(gate, "verify_asset") as asset:
            for field, value in cases:
                raw = worksheet(*self.rows[:2], self.rows[2] | {field: value})
                self.assertEqual(len(original(raw)), 3)
                self.sheet.write_bytes(raw)
                with self.assertRaisesRegex(gate.Blocked, "^retired_teleop_g1_"):
                    screen(self.root, signed=True)
            verify.assert_not_called()
            asset.assert_not_called()
        self.assertIs(prior.validate, original)

    def test_aliases_across_roles_and_lineage_fields(self):
        for split in gate.ROLES:
            for alias in ("d6a0d130ffdceb5d", "f179e6c139b6afaf", "e7b7cc8788c3d588",
                          "7a31a6c0ea9c5e38", "3b6b33cb4a963301"):
                with self.assertRaisesRegex(gate.Blocked, "retired_teleop_g1_lineage"):
                    validate(worksheet(fixture(split) | {"duplicate_group": alias}))

    def test_gr1_history_rights_and_roles_preserved(self):
        for _, row in challenges():
            with self.assertRaisesRegex(gate.Blocked, "^retired_gr1_"):
                validate(worksheet(row))
        for field, value, reason in (("source_sha256", min(gate.exclusion_index()), "excluded_digest"),
                                     ("split", "final", "prohibited_role"),
                                     ("revoked", "yes", "uncleared")):
            with self.assertRaisesRegex(gate.Blocked, reason):
                validate(worksheet(fixture() | {field: value}))

    def test_changed_or_missing_reference(self):
        for path in (self.sheet, self.root / "missing"):
            with patch("release.hold29.guard.REFERENCE", path):
                with self.assertRaisesRegex(gate.Blocked, "reconcile_hold29"):
                    screen(self.root)
        with patch("release.hold29.guard.PRIOR_PIN", "0"*64):
            with self.assertRaisesRegex(gate.Blocked, "reconcile_hold28"):
                screen(self.root)

    def test_predecode_recheck_uses_supplement(self):
        temp_ref = self.root / "reference"
        temp_ref.write_bytes(REFERENCE.read_bytes())
        with (patch("release.hold29.guard.REFERENCE", temp_ref),
              patch.object(gate, "verify") as verifier_stub,
              patch.object(gate, "verify_asset",
                           side_effect=lambda *_: temp_ref.write_bytes(b"changed"))):
            with self.assertRaisesRegex(gate.Blocked, "reconcile_hold29"):
                screen(self.root, signed=True)
            self.assertEqual(verifier_stub.call_count, 2)

    def test_cli_supplements_and_no_unsigned_fallback(self):
        env = os.environ.copy()
        env.pop("AISLEWATCH_INTAKE_PUBLIC_KEY", None)
        for mode, code, status in (("--declare", 0, "DECLARATIONS_ONLY"),
                                   ("--screen", 2, "QUARANTINE")):
            run = subprocess.run([sys.executable, "-B", "-m", "release.hold29", mode, str(self.root)],
                                 capture_output=True, env=env, timeout=15)
            self.assertEqual((run.returncode, run.stderr), (code, b""))
            report = json.loads(run.stdout)
            self.assertEqual(report["status"], status)
            self.assertIs(report["fit_authorized"], False)
            self.assertEqual(report["hold29"], RULE)
            if code:
                self.assertEqual(report["reason"], "no_trusted_key")
            else:
                self.assertEqual(report["supplement"], "hold28-gr1-v1")
                self.assertEqual(report["media_checked"], 0)


if __name__ == "__main__":
    unittest.main()
