import unittest
import csv
import tempfile
from pathlib import Path
from edge import follow_mark as fm
from test_item_tracks import frame,A


class GuidedChecks(unittest.TestCase):
    def test_mark_follows_motion_on_control(self):
        frames=[frame(((x,44),0)) for x in range(52,82,2)]
        path=fm.follow(frames,0,(88,68,32,40))
        self.assertIn(4,path)
        self.assertLessEqual(max(path),10)
        self.assertGreater(path[4][0],96)
        self.assertLess(abs(path[4][0]-104),7)

    def test_camera_cut_and_bad_boxes(self):
        raw=frame((A,0))
        frames=[raw,bytes([238])*len(raw)]
        self.assertEqual(list(fm.follow(frames,0,(88,68,32,40))),[0])
        for bad in [(0,0,4,6),(-1,0,12,15),(639,359,12,12),(0,0,170,30)]:
            with self.assertRaises(ValueError):
                fm.follow(frames,0,bad)

    def test_manual_and_estimated_are_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            marks={4:(20,40,50,39)}
            path={**marks,5:(23,41,50,39)}
            target=Path(temp)/"marks.csv"
            fm.save(target,path,marks,1.4,"unclear",5)
            with target.open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([r['source'] for r in rows],["operator","motion"])
            self.assertEqual(rows[0]["video_s"],"2.2")
            self.assertEqual(rows[1]["decision_video_s"],"2.4")
            with self.assertRaises(FileExistsError):
                fm.save(target,path,marks,1.4,"shelf",5)
            with self.assertRaises(ValueError):
                fm.save(target,path,marks,1.4,"unsupported",5)
