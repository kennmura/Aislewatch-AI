"""Re-run actual generated-media tests. Never contact a real device."""
from pathlib import Path
import json
import unittest
from .rehearse import run,FAULTS


class Replay(unittest.TestCase):
    def test_all_six_media_faults_and_recovery(self):
        record=Path(__file__).resolve().parents[5]/"release/runs/box19/report.json"
        expected=json.loads(record.read_text(encoding="ascii"))
        observed=run()
        self.assertEqual(observed["fixture"]["stale_events_accepted"],1)
        self.assertEqual(observed["status"],"NO-GO")
        self.assertFalse(observed["notifications"] or observed["hardware"] or observed["release"])
        self.assertIsNone(observed["availability"])
        self.assertIsNone(observed["real_delivery_latency"])
        self.assertIsNone(observed["real_coverage"])
        self.assertEqual(len(observed["sessions"]),12)
        for i,(condition,reason) in enumerate(FAULTS.items()):
            interrupted,recovered=observed["sessions"][i*2:i*2+2]
            self.assertEqual((interrupted["condition"],interrupted["result"]),(condition,reason))
            self.assertEqual(interrupted["local_events"],0)
            self.assertEqual(recovered["local_events"],1)
            self.assertGreater(recovered["clip_frames"],0)
            self.assertEqual(recovered["virtual_peak_ms"],3000)
        self.assertEqual(observed,expected)
