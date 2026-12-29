import os
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from edge import vision
from edge.vision_pose import LocalPose, PoseTracker


def pose(wrist, center=.55, confidence=.98):
    def point(x, y, score=.98):
        return SimpleNamespace(x=x, y=y, visibility=score, presence=score)
    points = [point(0, 0, .01) for _ in range(33)]
    for i, side in enumerate((-.05, .05)):
        points[11+i] = point(center+side, .35)
        points[23+i] = point(center+side, .65)
    points[15] = point(wrist, .52, confidence)
    return points


ZONE = [.15,.36,.16,.28]
MOTION = [.22, .235, .32, .44, .53, .54]


class PoseTests(unittest.TestCase):
    def gesture(self, frames, zone=ZONE):
        tracker = PoseTracker(zone, 5, 16/9)
        return [tracker.step(frame, i) for i, frame in enumerate(frames)]

    def test_association_and_dwell(self):
        frames = [[pose(x), pose(.88, .9)] for x in MOTION]
        frames[2].reverse()
        self.assertEqual(self.gesture(frames), [False]*5+[True])

    def test_ambiguity_missing_keypoints_and_late_returns(self):
        frames = [[pose(x)] for x in MOTION]
        for break_at_contact in ([], [pose(.27), pose(.38,.56)],
                                 [pose(.31, confidence=.25)], [pose(.23, center=.85)]):
            with self.subTest(observations=len(break_at_contact)):
                self.assertFalse(any(self.gesture(frames[:2]+[break_at_contact]+frames[2:])))
        self.assertFalse(any(self.gesture(frames[:2]+[[pose(.41)]]*15+frames[2:])))
        self.assertFalse(any(self.gesture(frames, [0,0,1,1])))
        self.assertFalse(any(self.gesture(frames, [.01,.01,.05,.05])))

    def test_unavailable_configuration(self):
        with self.assertRaises(vision.VisionError):
            LocalPose("/no/model/on/this/path.task", ZONE, 5, 16/9)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    @patch.dict(os.environ, AISLEWATCH_POSE_MODEL="mock.task")
    @patch("edge.vision_pose.LocalPose")
    def test_video_merge(self, loader):
        loader.return_value.observe.side_effect = lambda frame, i: i == 22
        fixture = Path(__file__).resolve().parents[1] / "samples" / "shelf-test.mp4"
        with tempfile.TemporaryDirectory() as tmp:
            events = []
            vision.run(str(fixture), False, [0,0,1,1], 50, Path(tmp), threading.Event(),
                       lambda _: None, events.append, lambda _: None)
            self.assertEqual([e["kind"] for e in events], ["hand_to_body"])
        loader.return_value.close.assert_called_once()
