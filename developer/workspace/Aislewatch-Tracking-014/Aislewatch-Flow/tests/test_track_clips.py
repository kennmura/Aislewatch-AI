"""Controlled local clip checks. No store accuracy or identity assertions."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from edge import track_clips as cli, vision


def view(file,offset_s=0):
    return dict(file=file,offset_s=offset_s,
                shelves={"=A":[.04,.10,.25,.38],"B":[.63,.10,.30,.38]},
                products=[[38/320,44/180,20/320,20/180]])


def footage():
    import cv2
    for x in [38]*5 + list(range(52,221,14)) + [220]*7:
        frame = np.full((180,320,3),44,np.uint8)
        frame[44:64,x:x+20] = (22,86,214)
        frame[48:54,x+2:x+18] = (92,215,235)
        frame[56:60,x+6:x+14] = (60,48,25)
        rgb = cv2.resize(frame,(vision.W,vision.H),interpolation=cv2.INTER_NEAREST)
        yield cv2.cvtColor(rgb,cv2.COLOR_BGR2YUV_I420).tobytes()


class ConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root/"setup.json"
        self.output = self.root/"results"

    def config_file(self,views,**config):
        self.config.write_text(json.dumps(dict(views=views,**config)),encoding="utf8")
        return self.config

    def test_bad_configuration_fails_before_decode(self):
        (self.root/"a.mp4").touch()
        a = view("a.mp4")
        cases = [dict(views=[]),dict(views=[a,a]),dict(views=[a,a],synchronized="true"),
                 dict(views=[a,a],synchronized=True),dict(views=[a]*5,synchronized=True),
                 dict(views=[a],duration_s=25),dict(views=[a],duration_s=False),
                 dict(views=[view("a.mp4",-.2)]),dict(views=[view("a.mp4",.3)]),
                 dict(views=[dict(a,products="guess")]),dict(views=[dict(a,unexpected=True)]),
                 dict(views=[dict(a,shelves={"A":[0,0,.4,True]})])]
        for config in cases:
            with self.subTest(cfg=config),self.assertRaises(ValueError):
                cli.run(self.config_file(**config),self.output)
        self.config.write_text('{"views":[],"views":[]}',encoding="utf8")
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            cli.run(self.config,self.output)
        self.assertFalse(self.output.exists())

    def test_no_url_or_share_paths(self):
        for path in ["https://example.invalid/video.mp4","rtsp://1.2.3.4/cam",
                     "file:///a.mp4","//server/share/video.mp4",r"\\server\share\video.mp4",
                     "source.mp4:ads","a\x00.mp4"]:
            with self.subTest(path=path),self.assertRaises(ValueError):
                cli._local(path)

    def test_existing_output_preserved(self):
        self.output.mkdir()
        keep = self.output/"summary.csv"
        keep.write_bytes(b"unchanged")
        with self.assertRaisesRegex(ValueError,"new output"):
            cli.run(self.config,self.output)
        self.assertEqual(keep.read_bytes(),b"unchanged")

    def test_sheet_formula_escape(self):
        for prefix in ("=","@","+","-","  =","＠"):
            self.assertTrue(cli._cell(prefix+"item").startswith("'"))
        self.assertEqual(cli._cell("Shelf 1"),"Shelf 1")

    @unittest.skipUnless(shutil.which("ffmpeg") and importlib.util.find_spec("cv2"),
                         "Requires FFmpeg and OpenCV")
    def test_two_encoded_views_with_offset_and_safe_exports(self):
        frames = list(footage())
        vision._encode(frames,self.root/"a.mp4")
        vision._encode([frames[0]]*2+frames+[frames[-1]]*3,self.root/"b.mp4")
        a,b = view("a.mp4"),view("b.mp4",.4)
        self.config_file([a,b],synchronized=True)
        report = cli.run(self.config,self.output)
        self.assertEqual(set(p.name for p in self.output.iterdir()),{"summary.csv","tracks.json"})
        self.assertEqual(report,json.loads((self.output/"tracks.json").read_text()))
        self.assertEqual(report["duration_s"],len(frames)/vision.FPS)
        self.assertFalse(report["verified"])
        [suggestion] = report["suggestions"]
        self.assertEqual(suggestion["members"],[[0,1],[1,1]])
        self.assertEqual(suggestion["destination"],"B")
        self.assertEqual(suggestion["support"],2)
        self.assertTrue(suggestion["review_required"])
        for row in report["views"]:
            [track] = row["tracks"]
            self.assertNotIn("signature",track)
            self.assertEqual(track["points"][0][0],0)
        with (self.output/"summary.csv").open(encoding="utf-8-sig",newline="") as f:
            [summary] = csv.DictReader(f)
            self.assertEqual(summary["source"],"'=A")
            self.assertEqual(summary["destination"],"B")
            self.assertEqual(summary["verified"],"False")
        # A bounded interval ending mid-transfer should abstain.
        cut = cli.run(self.config_file([a],duration_s=2.6),self.root/"short")
        self.assertEqual(cut["duration_s"],2.6)
        self.assertEqual(cut["suggestions"][0]["state"],"open")

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"Requires OpenCV")
    def test_optional_wrist_uses_local_models_and_releases_handles(self):
        (self.root/"a.mp4").touch()
        a = view("a.mp4")
        a["basket"] = a["shelves"].pop("B")
        self.config_file([a])
        wrist = (230/vision.H*2,54/180)
        with patch.object(cli,"_models") as get,patch.object(vision,"_frames",return_value=footage()):
            get.return_value.observe.return_value = ([(None,None,None,(None,wrist))],[])
            report = cli.run(self.config,self.output,pose=True)
            get.return_value.close.assert_called_once()
        self.assertTrue(report["views"][0]["tracks"][0]["wrist_support"])
        self.assertEqual(report["suggestions"][0]["state"],"open")
