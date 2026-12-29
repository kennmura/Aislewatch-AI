"""Pipeline and anti-leakage checks. All observations here are engineering fixtures."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from edge import behavior, continuity as ct, journey, sequence as seq, shelf_ml, vision
from tools import train_paths as lab, benchmark
from zipfile import ZipFile

AREA = seq.CALIBRATION
SAMPLE = Path(__file__).resolve().parents[1]/"samples"/"shelf-test.mp4"


def pose(x=.74, left=(.74, .59), right=(.73, .585)):
    return ((x, .48), .22, (x, .59), (left, right))


def gesture(tick):
    return [pose(left=(1.0, .49) if tick%35 < 10 else (.74,.59))]


def parameter(backend, bias=1.0):
    return dict(schema=backend.SCHEMA, mean=[0.]*backend.FEATURES, scale=[1.]*backend.FEATURES,
                weights=[0.]*backend.FEATURES, bias=bias, threshold=0.)


def record(y, shift, backend=ct, name="clip"):
    return lab.Result(name, y, [], [], [(19, np.full((1,backend.FEATURES), shift))])


class Paths(unittest.TestCase):
    def test_legacy_cross_track_failure_is_blocked(self):
        old, new = seq.Sequence(AREA), ct.Review(AREA)
        for i in range(20):
            people = [pose(1.05, (1.05,.52), None)] if i==0 else [pose(.45, (.45,.59), None)]
            legacy = old.observe(people, [], i)
            self.assertFalse(new.observe(people, [], i))
        self.assertTrue(legacy)

    def test_opposite_hand_disappearance_and_ambiguity(self):
        for issue in ("opposite","missing","ambiguous","gap","cut"):
            candidate = ct.Review(AREA, parameter(ct))
            for i in range(25):
                people = [pose(left=(1.,.49))] if i<10 else [pose()]
                if issue=="opposite" and i>=10:
                    people = [pose(left=None)]
                if issue=="missing" and i==10:
                    people = [pose(left=None)]
                if issue=="ambiguous" and i==10:
                    people = [pose(), pose(.76)]
                if issue=="gap" and i==10:
                    continue
                if issue=="cut" and i==10:
                    people = []
                self.assertFalse(candidate.observe(people, [], i), issue)

    def test_stationary_bag_does_not_trigger(self):
        d = ct.Review(AREA, parameter(ct))
        for i in range(100):
            self.assertFalse(d.observe([pose(1., (1., .49), None)], [(.9, .4, .2, .3)], i))
        self.assertEqual(len(d.windows.tracks[0].samples), 35)
        self.assertLessEqual(len(d.windows.tracks[0].arms[0]), 16)

    def test_genuine_same_arm_window_and_inbox_only(self):
        class Stub:
            def observe(self, tick):
                return gesture(tick), []
        d = behavior.Behavior("wrist_path", AREA, 50, Stub())
        hits = [e for tick in range(35) if (e:=d.step(tick,tick))]
        self.assertEqual([(e['kind'], e['offset']) for e in hits], [("wrist_path", 3.8)])
        for kind in ("wrist_path", "shelf_pattern"):
            self.assertEqual(journey._INITIAL[kind], ("review","normal",0,None))
        self.assertIsNone(d.finish())

    def test_offline_same_as_online_with_cooldown(self):
        params = parameter(ct)
        class Fake:
            def observe(self, i):
                return gesture(i), []
        with patch.object(vision, "_frames", lambda *a: (i for i in range(100))):
            rec = lab.extract(lab.Recording("test", SAMPLE, 1, "x", "test", AREA), Fake())
        engine = ct.Review(AREA, params)
        hits = [i for i in range(100) if engine.observe(gesture(i), [], i)]
        self.assertGreaterEqual(len(hits), 2)
        self.assertEqual(hits, lab.classify(rec, params))
        self.assertTrue(all(b-a>=35 for a,b in zip(hits,hits[1:])))
        self.assertEqual(rec.guarded, self._guarded())

    def _guarded(self):
        d = ct.Review(AREA)
        return [i for i in range(100) if d.observe(gesture(i), [], i)]

    def test_diagnostics_distinguish_invisible_and_outside(self):
        class Fake:
            def observe(self, i):
                return ([] if i<20 else [pose()]), []
        with patch.object(vision, "_frames", lambda *a: (i for i in range(40))):
            rec = lab.extract(lab.Recording("test", SAMPLE, 1, "x", "test", AREA), Fake())
        self.assertGreater(rec.gates["few_wrist_frames"], 0)
        self.assertGreater(rec.gates["outside_zone"], 0)
        self.assertEqual(rec.gates["scored"], 0)
        self.assertIsNone(rec.original_peak)

    def test_models_fail_closed(self):
        for backend in (ct, shelf_ml):
            params = parameter(backend)
            for invalid in ({"weights":[1.]}, {"threshold":float("nan")},
                            {"scale":[0.]*backend.FEATURES}, {"schema":"other"}):
                with self.assertRaises(ValueError):
                    backend.validate({**params, **invalid})
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"valid.json"
                path.write_text(json.dumps(params))
                self.assertEqual(backend.load(path), params)
                path.write_bytes(b"x"*70000)
                with self.assertRaises(ValueError):
                    backend.load(path)


class Training(unittest.TestCase):
    def test_recording_weights_and_validation(self):
        for backend in (ct, shelf_ml):
            train = [record(y, y+.01*i, backend) for y in (0,1) for i in range(5)]
            val = [record(y, y+.02*i, backend) for y in (0,1) for i in range(3)]
            m = lab.choose(val,lab.fit(train, backend))
            self.assertFalse(lab.classify(val[0], m))
            self.assertTrue(lab.classify(val[-1], m))
            self.assertEqual(m['validation_fp_budget'], 0)
            train[0].windows *= 17
            duplicate = lab.choose(val,lab.fit(train, backend))
            np.testing.assert_allclose(m['weights'], duplicate['weights'], rtol=1e-7, atol=1e-9)
            no_path = lab.Result('no-path', 1, [], [], [])
            _, table = lab.evaluate('test', [val[0], val[-1], no_path], m, backend)
            self.assertEqual(table[-1]['fn'], 1)
            self.assertEqual(table[-1]['missed_without_path'], 1)
            self.assertEqual(table[-1]['recall'], .5)

    def test_no_fit_with_empty_or_nonseparating_data(self):
        with self.assertRaises(ValueError):
            lab.fit([])
        with self.assertRaises(ValueError):
            lab.choose([record(0, 1.),record(1, 1.)],parameter(ct))

    def test_negative_windows_in_positive_clip(self):
        train = [record(y, y) for y in (0,1) for _ in range(4)]
        for r in train[4:]:
            r.windows.append((24, np.zeros((1,ct.FEATURES))))
        m = lab.fit(train)
        self.assertGreater(lab.peak(train[-1],m), lab.peak(train[0],m))

    def test_split_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            rows = []
            for label in (0,1):
                for i in range(9):
                    name = f"r{label}_{i}"
                    (base/(name+".mp4")).write_bytes(name.encode())
                    rows.append(dict(zip(lab.COLUMNS, (name, name+".mp4", label, "group"+str(i),
                        "train" if i<5 else "validation" if i<7 else "test", *AREA))))
            lab.write_csv(base/"ok.csv",rows)
            self.assertEqual(len(lab.manifest(base/"ok.csv")),18)
            for i, edit in enumerate([dict(group="group1"),dict(path=rows[0]["path"]),
                                     dict(label=2),dict(width=2),dict(height=.03),dict(split="unknown")]):
                these = deepcopy(rows)
                these[-1].update(edit)
                output = base/f"bad{i}.csv"
                lab.write_csv(output,these)
                with self.assertRaises((ValueError,vision.VisionError)):
                    lab.manifest(output)

    def test_holdout_does_not_change_fitted_file(self):
        cases = [lab.Recording(f"{s}{y}{i}", SAMPLE, y, str(i), s, AREA)
                 for s in lab.PARTS for y in (0,1) for i in range(4)]
        values = {r.name:r.label for r in cases}
        def get(r):
            return record(r.label, values[r.name], shelf_ml, r.name)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), patch.object(lab,"extract_motion",get):
            first, second = Path(folder)/"a", Path(folder)/"b"
            lab.run(cases,None,first,"test fixture",shelf_ml)
            for r in cases:
                if r.split=="test":
                    r.label = 1-r.label
            lab.run(cases,None,second,"test fixture",shelf_ml)
            self.assertEqual((first/"shelf-ml.json").read_bytes(), (second/"shelf-ml.json").read_bytes())
            self.assertNotEqual((first/"metrics.csv").read_bytes(), (second/"metrics.csv").read_bytes())


class Shelf(unittest.TestCase):
    def test_static_exposure_and_reset(self):
        m = shelf_ml.Review(AREA, parameter(shelf_ml))
        for tick in range(55):
            data = bytes([65+40*(tick%2)])*vision.NBYTES
            self.assertIsNone(m.step(data,tick))
        self.assertEqual(len(m.windows.frames),20)
        m.step(data,100)
        self.assertEqual(len(m.windows.frames),1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Requires FFmpeg")
    def test_stream_replay_and_video_decode(self):
        rec = lab.extract_motion(lab.Recording("fixture", SAMPLE, 0, "g", "test", AREA))
        self.assertGreater(len(rec.windows),0)
        self.assertEqual(rec.windows[0][1].shape, (1,shelf_ml.FEATURES))
        weights = parameter(shelf_ml)
        detector = shelf_ml.Review(AREA, weights)
        hits = []
        with tempfile.TemporaryDirectory() as tmp:
            vision.run(str(SAMPLE),False,AREA,50,Path(tmp),threading.Event(),
                       lambda _:None,hits.append,lambda _:None,cue_detector=detector)
            self.assertEqual([int(round(h["offset"]*5)) for h in hits],lab.classify(rec,weights))
            self.assertEqual(hits[0]["kind"],"shelf_pattern")
            for e in hits:
                self.assertGreater(sum(1 for _ in vision._frames(str(e["clip"]),False,threading.Event())),0)


class SourceArchives(unittest.TestCase):
    def test_splits_duplicates_and_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"example.zip"
            with ZipFile(path, "x") as z:
                for label,n in (("normal",90),("shoplifting",93)):
                    for i in range(1,n+1):
                        if label=="shoplifting" and i==49:
                            continue
                        j = {51:50,52:44,56:55}.get(i,i) if label=="normal" else i
                        z.writestr(f"Dataset/{label}/{label}-{i}.mp4", f"{label}-{j}")
                z.writestr("README.txt","No extraction of extra contents")
            with benchmark.recordings(path) as (rows,verified):
                self.assertFalse(verified)
                self.assertEqual([sum(c.split==part for c in rows) for part in lab.PARTS],[70,20,89])
                self.assertEqual(sum(c.label for c in rows if c.split=="test"),47)
                self.assertNotIn("normal-51", [c.name for c in rows])
                self.assertTrue(rows[0].path.exists())
            self.assertFalse(rows[0].path.exists())
            self.assertTrue(path.exists())

    def test_invalid_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bad.zip"
            with ZipFile(path,"x") as z:
                z.writestr("../normal/normal-1.mp4", "bad")
            with self.assertRaises(ValueError), benchmark.recordings(path):
                self.fail("Unsafe path was accepted")
