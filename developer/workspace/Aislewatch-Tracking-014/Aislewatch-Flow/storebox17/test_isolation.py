import os,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from storebox17.private_home import initialize,directory
class Isolation(unittest.TestCase):
    def test_keep_unrelated_data(self):
        with tempfile.TemporaryDirectory() as p,patch.dict(os.environ,{},clear=True):
            h=Path(p)
            db=h/'edge.sqlite3'
            db.write_bytes(b'existing')
            with self.assertRaises(RuntimeError):initialize(h)
            self.assertEqual(db.read_bytes(),b'existing')
            self.assertEqual(list(h.iterdir()),[db])
    def test_empty_then_reopen(self):
        with tempfile.TemporaryDirectory() as p,patch.dict(os.environ,{},clear=True):
            h=Path(p)
            initialize(h)
            (h/'edge.sqlite3').touch()
            initialize(h)
            with patch.dict(os.environ,AISLEWATCH_DEVICE_TOKEN="test"),self.assertRaises(RuntimeError):initialize(h)
    def test_no_production_fallback(self):
        with patch.dict(os.environ,AISLEWATCH_HOME="legacy",AISLEWATCH_PREVIEW_HOME=""):
            self.assertEqual(directory().name,'.aislewatch-preview-017')
            with self.assertRaises(RuntimeError):directory(Path.home()/'.aislewatch')
