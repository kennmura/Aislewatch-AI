"""Generated rasters and ephemeral test keys only. Never use these keys for intake."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import csv
import hashlib
import io
import json
import os
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import cv2
import numpy as np

from . import gate, media
from .__main__ import main


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def declaration(i, role):
    row = {k: sha(k + str(i))[:16] for k in ("video_id", *gate.GROUPS)}
    row.update({k: sha(k + str(i)) for k in gate.DIGESTS})
    row.update({k: "yes" for k in gate.GRANTS})
    today = gate.today()
    row.update(split=role, vertical="apparel" if i == 1 else "grocery", origin="staged",
               valid_from=str(today - timedelta(days=3)), checked_on=str(today),
               expires_on=str(today + timedelta(days=3)), delete_by=str(today + timedelta(days=2)),
               revoked="no", training="yes" if role == "train" else "no",
               scope="public_aisle_no_audio", clearance="independent_clear")
    return row


def movie(path, seed, trim=0, mirror=False, flat=False, count=60):
    width, height = 128, 96
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (width, height))
    if not out.isOpened():
        raise RuntimeError("MP4 fixture encoder missing")
    try:
        rng = np.random.default_rng(seed)
        for i in range(count):
            tiles = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
            if i < trim:
                continue
            img = cv2.resize(tiles, (width, height), interpolation=cv2.INTER_NEAREST)
            if flat:
                img[:] = 0
            out.write(cv2.flip(img, 1) if mirror else img)
    finally:
        out.release()
    return hashlib.sha256(path.read_bytes()).hexdigest()


class IntakeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=gate.HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "aw-intake-1edca2bc12345fff"
        (self.root / "assets").mkdir(parents=True)
        self.csv = self.root / "worksheet.csv"
        self.sig = self.root / "worksheet.sig"
        self.key = Ed25519PrivateKey.generate()
        self.public = self.key.public_key().public_bytes_raw().hex()
        env = patch.dict(os.environ, {"AISLEWATCH_INTAKE_PUBLIC_KEY": self.public})
        env.start()
        self.addCleanup(env.stop)
        self.rows = [declaration(i, role) for i, role in enumerate(gate.ROLES)]

    def write(self):
        with self.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=gate.FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        self.sig.write_bytes(self.key.sign(gate.DOMAIN + self.csv.read_bytes()))

    def path(self, index):
        return self.root / "assets" / (self.rows[index]["video_id"] + ".mp4")

    def make(self):
        for i, row in enumerate(self.rows):
            row["sha256"] = movie(self.path(i), 1234 + i)
        self.write()

    def stop(self, code):
        with self.assertRaisesRegex(gate.Blocked, "^" + code + "$"):
            gate.screen(self.root, signed=True)

    def rejected(self, code, **updates):
        with patch.dict(self.rows[-1], updates), patch.object(gate, "verify_asset") as opened:
            self.write()
            self.stop(code)
            opened.assert_not_called()

    def test_empty_template_no_qualification(self):
        self.csv.write_bytes((gate.HERE / "worksheet.csv").read_bytes())
        self.stop("no_captures")

    def test_declarations_never_touch_media(self):
        self.write()
        self.sig.unlink()
        with patch.object(gate, "verify_asset") as opened:
            report = gate.screen(self.root)
            self.assertEqual(report["status"], "DECLARATIONS_ONLY")
            self.assertEqual(report["media_checked"], 0)
            opened.assert_not_called()

    def test_all_protected_and_unknown_roles_rejected_before_assets(self):
        for role in ("sealed", "final", "test", "shadow", "regression", "train ", "", "VAL"):
            with self.subTest(role=role):
                self.rejected("prohibited_role", split=role)

    def test_withdrawn_or_unapproved(self):
        for key in ("revoked", "clearance", "scope"):
            self.rejected("uncleared", **{key: "revoked"})
        for key in gate.GRANTS:
            self.rejected("missing_or_excess_permission", **{key: ""})
        self.rejected("missing_or_excess_permission", training="yes")
        for key in gate.DIGESTS:
            self.rejected("digest_format", **{key: "pending"})
        with patch.dict(self.rows[0], training="no"):
            self.rejected("missing_or_excess_permission")

    def test_utc_expiry_checks_each_time(self):
        today = gate.today()
        for key, offset in (("valid_from", 1), ("checked_on", -1), ("delete_by", 0),
                            ("delete_by", 4), ("expires_on", 0)):
            self.rejected("stale_permission", **{key: str(today + timedelta(days=offset))})
        self.rejected("invalid_date", expires_on="later")

    def test_group_separation(self):
        for key in gate.GROUPS:
            with self.subTest(group=key):
                self.rejected("lineage_overlap", **{key: self.rows[0][key]})
        self.rejected("exact_duplicate", video_id=self.rows[0]["video_id"])
        self.rejected("exact_duplicate", sha256=self.rows[0]["sha256"])
        self.rejected("source_overlap", source_sha256=self.rows[0]["sha256"])
        self.rejected("source_overlap", sha256=self.rows[0]["source_sha256"])

    def test_site_consistency_within_role(self):
        self.rows.append(declaration(3, "train"))
        self.rejected("inconsistent_site", camera_id=self.rows[0]["camera_id"])

    def test_cross_column_recording_link(self):
        self.rejected("lineage_overlap", parent_id=self.rows[0]["video_id"])
        self.rejected("lineage_overlap", video_id=self.rows[0]["parent_id"])

    def test_original_must_belong_to_one_store(self):
        self.rows.append(declaration(3, "train"))
        ref = self.rows[0]
        for k, other in (("parent_id", "parent_id"), ("parent_id", "video_id"),
                         ("source_sha256", "source_sha256"), ("source_sha256", "sha256"),
                         ("sha256", "source_sha256"), ("duplicate_group", "duplicate_group")):
            with self.subTest(field=k, other=other):
                self.rejected("inconsistent_site", **{k: ref[other]})
        self.rows[-1].update(store_id=ref["store_id"], parent_id=ref["video_id"],
                             source_sha256=ref["sha256"])
        self.write()
        self.assertEqual(gate.screen(self.root)["status"], "DECLARATIONS_ONLY")

    def test_ledger_and_parent(self):
        history = gate.exclusion_index()
        self.assertEqual(len(history), 741)
        for k in ("sha256", "source_sha256"):
            self.rejected("excluded_digest", **{k: sorted(history)[0]})
        with patch.object(gate, "HISTORY", gate.HERE / "worksheet.csv"):
            self.rejected("exclusion_index_changed")
        with patch.object(gate, "JOURNAL", gate.HERE / "worksheet.csv"):
            self.rejected("reconcile_consumed_journal")

    def test_unsigned_signature_and_missing_role(self):
        self.write()
        with patch.object(gate, "verify_asset") as opened:
            self.sig.write_bytes(b"\x00" * 64)
            self.stop("bad_signature")
            self.write()
            self.csv.write_bytes(self.csv.read_bytes().replace(b"apparel", b"grocery"))
            self.stop("bad_signature")
            with patch.dict(os.environ, {"AISLEWATCH_INTAKE_PUBLIC_KEY": ""}):
                self.stop("no_trusted_key")
            self.rows.pop()
            self.write()
            self.stop("missing_role")
            opened.assert_not_called()

    def test_no_path_inputs(self):
        self.rejected("opaque_id", video_id="../sealed/000001")
        self.rejected("opaque_id", video_id="C:/recording.mp4")
        self.write()
        self.csv.write_bytes(self.csv.read_bytes().replace(b"video_id,", b"video_id,path,"))
        self.stop("worksheet_columns")
        with self.assertRaisesRegex(gate.Blocked, "restricted_path"):
            gate.screen(self.root.parent / "shadow" / self.root.name, signed=True)
        with self.assertRaisesRegex(gate.Blocked, "dedicated_root_required"):
            gate.screen("rtsp://example.invalid/view")

    def test_no_hard_link(self):
        self.write()
        try:
            os.link(self.csv, self.root / "copy.csv")
        except PermissionError:
            # Restricted Windows sandboxes may prohibit creating real hard links.
            self.simulate_entry(st_nlink=2, code="indirect_file")
        else:
            self.stop("indirect_file")

    def simulate_entry(self, code, **change):
        original = Path.lstat

        def modified(path):
            item = original(path)
            if path != self.csv:
                return item
            attrs = dict(st_mode=item.st_mode, st_nlink=item.st_nlink)
            return SimpleNamespace(**(attrs | change))

        with patch.object(Path, "lstat", modified):
            self.stop(code)

    def test_reparse_point_metadata(self):
        self.write()
        self.simulate_entry(st_file_attributes=1024, code="indirect_path")

    def test_last_hash_mismatch_before_decode(self):
        self.make()
        self.path(2).write_bytes(b"truncated")
        with patch.object(media, "sample") as decoder:
            self.stop("asset_changed")
            decoder.assert_not_called()

    def test_no_extra_track_or_external_reference(self):
        self.make()
        original = self.path(2).read_bytes()
        for key, new, code in ((b"vide", b"soun", "video_only"),
                               (b"url ", b"urn ", "external_reference")):
            changed = original.replace(key, new, 1)
            self.path(2).write_bytes(changed)
            self.rows[2]["sha256"] = hashlib.sha256(changed).hexdigest()
            self.write()
            with patch.object(media, "sample") as decoder:
                self.stop(code)
                decoder.assert_not_called()

    def test_bounded_or_flat_video_quarantine(self):
        self.make()
        self.rows[0]["sha256"] = movie(self.path(0), 2178, flat=True)
        self.write()
        self.stop("uninformative_video")
        self.rows[0]["sha256"] = movie(self.path(0), 2178, count=48)
        self.write()
        self.stop("unsupported_timing_or_size")

    def test_trimmed_mirrored_reencode(self):
        self.make()
        self.rows[2]["sha256"] = movie(self.path(2), 1234, trim=5, mirror=True)
        self.assertNotEqual(self.rows[0]["sha256"], self.rows[2]["sha256"])
        self.write()
        self.stop("visual_overlap")

    def test_all_high_motion_trim_phases(self):
        self.make()
        for trim in range(1, 11):
            for mirrored in (False, True):
                with self.subTest(trim=trim, mirrored=mirrored):
                    self.rows[2]["sha256"] = movie(self.path(2), 1234, trim=trim, mirror=mirrored)
                    self.write()
                    self.stop("visual_overlap")

    def test_phase_comparison_is_direction_independent(self):
        self.make()
        self.rows[0]["sha256"] = movie(self.path(0), 1236, trim=1, mirror=True)
        self.write()
        self.stop("visual_overlap")

    def test_phase_requires_three_ordered_distinct_pairs(self):
        def sequence(indices):
            vectors = np.zeros((len(indices), 48), dtype=np.int8)
            vectors[np.arange(len(indices)), indices] = 127
            return vectors, list(range(len(indices)))
        source = sequence([0, 1, 2])
        self.assertTrue(media.phase_overlap(source, sequence([0, 8, 1, 9, 2])))
        self.assertFalse(media.phase_overlap(source, sequence([2, 1, 0])))
        self.assertFalse(media.phase_overlap(source, sequence([0, 0, 1])))
        self.assertFalse(media.phase_overlap(sequence([0, 0, 0]), sequence([8, 0, 9])))

    def test_decoded_disjoint_clips_do_not_grant_approval(self):
        self.make()
        report = gate.screen(self.root, signed=True)
        self.assertEqual(report, dict(status="AWAITING_HUMAN_REVIEW", media_checked=3,
                                    fit_authorized=False, release="NO-GO", pairs_checked=3,
                                    counts={"train": 1, "val": 1, "calibration": 1}))

    def test_changed_during_screen_does_not_reach_review(self):
        self.make()
        original = media.sample

        def observe(path, signatures):
            result = original(path, signatures)
            if path == self.path(2):
                self.path(0).write_bytes(b"mutated")
            return result

        with patch.object(media, "sample", observe):
            self.stop("asset_changed")

    def test_signature_from_untrusted_key(self):
        self.write()
        wrong = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
        with patch.dict(os.environ, {"AISLEWATCH_INTAKE_PUBLIC_KEY": wrong}):
            self.stop("bad_signature")

    def test_private_output(self):
        self.write()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--screen", str(self.root)]), 2)
        self.assertEqual(json.loads(output.getvalue()), {"status": "QUARANTINE",
                         "reason": "unreadable_input_or_missing_dependency", "release": "NO-GO",
                         "fit_authorized": False})
