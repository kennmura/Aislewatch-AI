"""Desktop data flow only. No Tk windows, server or network access."""
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from edge import track_desktop as ui, vision


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.view = ui.View(self.root/"a.mp4",None)

    def test_normalized_reverse_drag_and_named_shelves(self):
        v = self.view
        v.add("Shelf 3",(160,180),(-20,-40))
        v.add("Product",(20,24),(52,60))
        v.add("Basket",(380,220),(700,430))
        cfg = ui.configuration([v],False,"6.2")
        self.assertEqual(cfg["duration_s"],6.2)
        self.assertEqual(cfg["views"][0]["shelves"],{"Shelf 3":[0,0,.25,.5]})
        self.assertEqual(len(cfg["views"][0]["products"]),1)
        self.assertEqual(cfg["views"][0]["basket"],[380/640,220/360,260/640,140/360])

    def test_rejected_drag_does_not_mutate_existing_marks(self):
        v = self.view
        with self.assertRaises(ValueError):
            v.add("Basket",(4,6),(100,100))
        v.add("Shelf 1",(0,0),(250,180))
        for k,p,q in [("Basket",(60,60),(150,150)),("Shelf 1",(400,30),(490,100)),
                      ("Product",(410,100),(435,125)),("Product",(2,2),(3,3))]:
            with self.assertRaises((ValueError,vision.VisionError)):
                v.add(k,p,q)
            self.assertEqual(len(v.marks),1)

    def test_sync_and_time(self):
        for value in ["2.1","-1","61","nan","?", "inf"]:
            with self.assertRaises(ValueError):
                ui.seconds(value,0,60)
        views = [self.view,ui.View(self.root/"b.mp4",None,.4)]
        for v in views:
            v.add("Shelf 1",(20,20),(240,180))
        with self.assertRaises(ValueError):
            ui.configuration(views,False,"10")
        self.assertEqual(ui.configuration(views,True,"10")["views"][1]["offset_s"],.4)

    def test_private_config_removed_if_analysis_fails(self):
        with patch.object(ui.track_clips,"run",side_effect=ValueError("bad input")) as run:
            with self.assertRaises(ValueError):
                ui.export({},self.root,False)
            self.assertFalse(run.call_args.args[0].exists())

    def test_summary_includes_review_cues(self):
        report = dict(duration_s=3,views=[dict(index=0,interrupted=True,shelf_check=dict(reason="Shelf changed"))],
                      suggestions=[dict(start=1,source="Shelf 1",destination=None,state="open",
                                        reason="Check footage",members=[[0,1]])])
        text = ui.summary(report,self.root)
        for item in ["1 unresolved","Destination unclear","View 1 changed","Shelf changed","Check footage"]:
            self.assertIn(item,text)

    @unittest.skipUnless(shutil.which("ffmpeg") and importlib.util.find_spec("cv2"),"FFmpeg and OpenCV required")
    def test_real_decoder_and_output_without_launching_gui(self):
        raw = lambda y: bytes([y])*vision.SIZE+bytes([128])*(vision.SIZE//2)
        vision._encode([raw(45)]*2+[raw(156)]*10,self.view.file)
        first = ui.preview(self.view.file,0)
        second = ui.preview(self.view.file,.4)
        self.assertEqual(first.size,(640,360))
        self.assertGreater(second.getpixel((50,50))[0]-first.getpixel((50,50))[0],70)
        self.view.add("Shelf 1",(4,6),(222,124))
        self.view.offset = .4
        cfg = ui.configuration([self.view],False,"24")
        p,result = ui.export(cfg,self.root,False)
        self.assertEqual({x.name for x in p.iterdir()},{"summary.csv","tracks.json"})
        self.assertEqual(result["duration_s"],2.)
        self.assertEqual(result,json.loads((p/"tracks.json").read_text()))
        self.assertIn("No item path",ui.summary(result,p))
