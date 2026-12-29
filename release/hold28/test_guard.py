"""Generated metadata only. Signed-flow tests replace verifier and decoder with local stubs."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from release.intake import gate, media
from . import guard
from .replay import FAMILY, RUN, challenges, cli, fixture, worksheet


class GuardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=RUN)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "aw-intake-abcdef1200000000"
        self.root.mkdir()
        self.sheet = self.root / "worksheet.csv"
        self.rows = [fixture(role) for role in gate.ROLES]
        self.sheet.write_bytes(worksheet(*self.rows))

    def test_45_legacy_acceptances_blocked_before_verifier_or_media(self):
        cases = list(challenges())
        self.assertEqual(len(cases), 45)
        with (patch.object(gate, "verify") as verify,
              patch.object(gate, "verify_asset") as asset,
              patch.object(media, "check_container") as container,
              patch.object(media, "sample") as sample):
            for field, row in cases:
                with self.subTest(field=field):
                    raw = worksheet(*self.rows[1:], row)
                    self.assertEqual(gate.validate(raw)[-1], row)
                    self.sheet.write_bytes(raw)
                    with self.assertRaisesRegex(gate.Blocked, "^retired_gr1_"):
                        guard.screen(self.root, signed=True)
            for call in (verify, asset, container, sample):
                call.assert_not_called()

    def test_canonical_opaque_family_in_all_roles(self):
        self.assertEqual(FAMILY, guard.FAMILY)
        for split in gate.ROLES:
            row = fixture(split) | {"family_id": FAMILY}
            with self.assertRaisesRegex(gate.Blocked, "^retired_gr1_family$"):
                guard.validate(worksheet(row))

    def test_historical_and_new_sources_are_disjoint(self):
        historical = gate.exclusion_index()
        retired, ids = guard._retired()
        self.assertEqual((len(historical | retired), len(ids)), (752, 11))
        for key in ("source_sha256", "sha256"):
            with self.assertRaisesRegex(gate.Blocked, "^excluded_digest$"):
                guard.validate(worksheet(fixture() | {key: min(historical)}))

    def test_exact_reference_bytes_required(self):
        for attr in ("MANIFEST", "AUDIT", "RECORDS", "PILOT"):
            with self.subTest(attr=attr):
                altered = self.root / "copy"
                altered.write_bytes(getattr(guard, attr).read_bytes() + b" ")
                with patch.object(guard, attr, altered):
                    with self.assertRaisesRegex(gate.Blocked, "^reconcile_hold28$"):
                        guard.screen(self.root)

    def test_historical_dependencies_required(self):
        for attr, reason in (("JOURNAL", "reconcile_consumed_journal"),
                             ("HISTORY", "exclusion_index_changed")):
            with patch.object(gate, attr, self.sheet):
                with self.assertRaisesRegex(gate.Blocked, reason):
                    guard.screen(self.root)

    def test_missing_reference_fails_closed(self):
        with patch.object(guard, "MANIFEST", self.root / "missing"):
            with self.assertRaisesRegex(gate.Blocked, "^reconcile_hold28$"):
                guard.screen(self.root)

    def test_legacy_metadata_rules_still_mandatory(self):
        for field, value, reason in (("split", "final", "prohibited_role"),
                                     ("training", "no", "missing_or_excess_permission"),
                                     ("revoked", "yes", "uncleared"),
                                     ("checked_on", "1970-01-01", "stale_permission"),
                                     ("family_id", FAMILY.upper(), "opaque_id"),
                                     ("source_sha256", "", "digest_format")):
            with self.assertRaisesRegex(gate.Blocked, reason):
                guard.validate(worksheet(fixture() | {field: value}))
        with self.assertRaisesRegex(gate.Blocked, "lineage_overlap"):
            guard.validate(worksheet(fixture(), fixture("val") | {"family_id": fixture()["family_id"]}))

    def test_legacy_entry_point_cannot_fail_open(self):
        with patch.object(gate, "screen", return_value={"fit_authorized": True}):
            with self.assertRaisesRegex(gate.Blocked, "legacy_screen_changed"):
                guard.screen(self.root)
        with patch.object(gate, "screen", side_effect=gate.Blocked("no_captures")):
            with self.assertRaisesRegex(gate.Blocked, "no_captures"):
                guard.screen(self.root)

    def test_changed_worksheet_between_declaration_reads(self):
        original = gate.screen

        def replace_after_read(*args, **kwargs):
            result = original(*args, **kwargs)
            self.sheet.write_bytes(worksheet(*reversed(self.rows)))
            return result

        with patch.object(gate, "screen", side_effect=replace_after_read):
            with self.assertRaisesRegex(gate.Blocked, "worksheet_changed"):
                guard.screen(self.root)

    def test_no_asset_access_without_all_roles_or_signature(self):
        with (patch.object(gate, "verify_asset") as asset,
              patch.object(gate, "verify", side_effect=gate.Blocked("bad_signature")) as verify):
            with self.assertRaisesRegex(gate.Blocked, "bad_signature"):
                guard.screen(self.root, signed=True)
            self.sheet.write_bytes(worksheet(fixture()))
            with self.assertRaisesRegex(gate.Blocked, "missing_role"):
                guard.screen(self.root, signed=True)
            verify.assert_called_once()
            asset.assert_not_called()

    def test_mislabeled_generated_bytes_stop_before_container(self):
        assets = self.root / "assets"
        assets.mkdir()
        for index, row in enumerate(self.rows):
            payload = f"placeholder {index}".encode()
            (assets / (row["video_id"] + ".mp4")).write_bytes(payload)
            row["sha256"] = sha256(payload).hexdigest()
        self.rows[-1]["sha256"] = "9" * 64
        self.sheet.write_bytes(worksheet(*self.rows))
        with patch.object(gate, "verify"), patch.object(media, "check_container") as container:
            with self.assertRaisesRegex(gate.Blocked, "asset_changed"):
                guard.screen(self.root, signed=True)
            container.assert_not_called()

    def test_second_reference_check_before_container(self):
        with (patch.object(gate, "verify"),
              patch.object(gate, "verify_asset"),
              patch.object(guard, "_retired", side_effect=[guard._retired(),
                                                            gate.Blocked("reconcile_hold28")]),
              patch.object(media, "check_container") as container):
            with self.assertRaisesRegex(gate.Blocked, "reconcile_hold28"):
                guard.screen(self.root, signed=True)
            container.assert_not_called()

    def _stub_flow(self, stack):
        replace = lambda obj, name, **kw: stack.enter_context(patch.object(obj, name, **kw))
        verify = replace(gate, "verify")
        asset = replace(gate, "verify_asset")
        container = replace(media, "check_container")
        sample = replace(media, "sample", side_effect=[(k, k) for k in range(3)])
        phase = replace(media, "phase_overlap", return_value=False)
        pilot = SimpleNamespace(__file__=str(guard.PILOT), signatures=None, compare=None)
        compare = replace(pilot, "compare", return_value=None)
        replace(guard, "import_module", return_value=pilot)
        return verify, asset, container, sample, compare, phase

    def test_stub_flow_rechecks_assets_and_all_pairs_without_authorization(self):
        with ExitStack() as stack:
            mocks = self._stub_flow(stack)
            result = guard.screen(self.root, signed=True)
            self.assertEqual([m.call_count for m in mocks], [3, 6, 3, 3, 3, 3])
            self.assertEqual(result["status"], "AWAITING_HUMAN_REVIEW")
            self.assertIs(result["fit_authorized"], False)
            self.assertEqual(result["release"], "NO-GO")

    def test_either_overlap_check_blocks_entire_batch(self):
        for index in (-1, -2):
            with ExitStack() as stack:
                self._stub_flow(stack)[index].return_value = True
                with self.assertRaisesRegex(gate.Blocked, "visual_overlap"):
                    guard.screen(self.root, signed=True)

    def test_post_decode_drift_blocks_entire_batch(self):
        with ExitStack() as stack:
            mocks = self._stub_flow(stack)
            mocks[1].side_effect = [None] * 5 + [gate.Blocked("asset_changed")]
            with self.assertRaisesRegex(gate.Blocked, "asset_changed"):
                guard.screen(self.root, signed=True)

    def test_no_unsigned_fallback_or_leaky_cli(self):
        self.sheet.write_bytes(b"private-customer-identifier,\xff\xfe")
        code, report = cli(self.root, "--screen")
        self.assertEqual((code, report["status"]), (2, "QUARANTINE"))
        self.assertIs(report["fit_authorized"], False)
        self.assertNotIn("private-customer", json.dumps(report))
        code, report = cli(self.root, "--unknown")
        self.assertEqual((code, report["status"]), (2, "QUARANTINE"))

    def test_restricted_path(self):
        with self.assertRaisesRegex(gate.Blocked, "^restricted_path$"):
            guard.screen(self.root / "final" / self.root.name)


if __name__ == "__main__":
    unittest.main()
