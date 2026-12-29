import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import RLock
from edge.db import Storage,stamp
from edge import flow
from storebox17.media import extend,recover

class MediaRace(unittest.TestCase):
    def test_retry_and_preserve(self):
        with TemporaryDirectory() as p:
            s=Storage(p)
            s.initialize()
            with s.open(True) as db:
                flow.migrate(db)
                db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,offset,evidence)
                 VALUES('a','b','test','shelf_change','demo',?,1,0,'extending')""",(stamp(),))
            old=s.media/'a.mp4'
            old.write_bytes(b'short')
            new=s.work/'replacement.mp4'
            new.write_bytes(b'full')
            info=dict(clip=new,clip_start=0,duration=10)
            backup=s.media/'a.previous'
            backup.write_bytes(b'short')
            old.write_bytes(b'uncommitted')
            recover(s)
            self.assertEqual(old.read_bytes(),b'short')
            self.assertFalse(backup.exists())
            with self.assertRaises(KeyError):extend(s,RLock(),'a',dict(clip=new))
            self.assertEqual(old.read_bytes(),b'short')
            new.write_bytes(b'full')
            with patch('storebox17.media.os.replace',side_effect=PermissionError()),patch('storebox17.media.time.sleep'):
                self.assertFalse(extend(s,RLock(),'a',info))
                self.assertFalse(backup.exists())
                self.assertFalse(new.with_suffix('.backup').exists())
            with patch('pathlib.Path.replace',side_effect=PermissionError()),patch('storebox17.media.time.sleep'):
                self.assertFalse(extend(s,RLock(),'a',info))
                self.assertEqual(old.read_bytes(),b'short')
            with s.open() as db:self.assertEqual(db.execute('SELECT evidence FROM events').fetchone()[0],'short')
            actual=Path.replace
            times=[]
            def transient(path,other):
                times.append(1)
                if len(times)<3:raise PermissionError()
                return actual(path,other)
            with patch('pathlib.Path.replace',transient):self.assertTrue(extend(s,RLock(),'a',info))
            self.assertEqual(old.read_bytes(),b'full')
            with s.open() as db:self.assertEqual(tuple(db.execute('SELECT evidence,duration FROM events').fetchone()),('saved',10))
            with s.open(True) as db:db.execute('DELETE FROM events')
            self.assertFalse(extend(s,RLock(),'a',info))
