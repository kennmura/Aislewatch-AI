from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from . import procedural as d, crossfit as replay


class Fitting(TestCase):
    def test_family_integrity(self):
        self.assertEqual(d.config()["recordings"],[])
        self.assertEqual(len(d.config()["geometry_groups"]["train"]),12)
        with patch.dict(d.shape.FAMILIES,validation=d.loc.FAMILIES["train"]):
            with self.assertRaisesRegex(ValueError,"Overlapping"):
                d.config()

    def test_external_inputs_refused(self):
        with self.assertRaisesRegex(ValueError,"crop access"):
            d.deny_archive("anything")
        with self.assertRaises(ValueError):
            d.loc.samples("calibration",[object()])
        with self.assertRaises(ValueError):
            d.shape.batch("diagnostic",[object()])

    def test_source_hash(self):
        x=np.zeros((4,8),np.float32)
        self.assertEqual(replay.fingerprint(x),replay.fingerprint(x.copy()))
        for y in (x.T,x.view(np.uint32),x+1):
            self.assertNotEqual(replay.fingerprint(x),replay.fingerprint(y))

    def test_incompatible_geometry(self):
        with TemporaryDirectory() as root:
            dst=Path(root)
            d.write(dst/"fit.json",dict(inputs=d.config(),source_hashes=["recording"]))
            with self.assertRaisesRegex(ValueError,"Changed model"):
                d.restore(dst)

    def test_model_drift(self):
        with TemporaryDirectory() as root:
            dst=Path(root)
            d.write(dst/"fit.json",dict(inputs=d.config(),source_hashes=[],weights="0"*64))
            (dst/"weights.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Changed model"):
                d.restore(dst)

    def test_arms(self):
        self.assertEqual(replay.ARMS,("original","geometry","locator","both"))
        self.assertEqual(len(set(replay.ARMS)),4)
