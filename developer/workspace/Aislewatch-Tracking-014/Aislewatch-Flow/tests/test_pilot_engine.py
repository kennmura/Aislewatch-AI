import csv,json,unittest,tempfile
from pathlib import Path
from threading import Event
from unittest.mock import patch
import numpy as np
from edge import pilot,track_clips,item_fusion,reacquire,vision
from edge.pilot_features import weights, KINDS
from edge.pilot_state import Episode,Observation
from tools.pilot_regression import KIT,APP,read
from tools.pilot_validation import fixture

class PilotEngine(unittest.TestCase):
    def test_clocks(self):
        e=pilot.Engine({'rack':[.1,.1,.4,.4]})
        f=np.zeros((360,640,3),dtype=np.uint8)
        e.step(0,f)
        with self.assertRaises(vision.VisionError):e.step(0,f)
        with self.assertRaises(vision.VisionError):e.step(.2,255-f)
        self.assertEqual(e.events,[])

    def test_playlist(self):
        with tempfile.TemporaryDirectory(dir=APP) as tmp:
            f=Path(tmp)/'bad.mp4'
            f.write_text('#EXTM3U\nbad')
            with self.assertRaises(vision.VisionError):pilot.analyze(f,{'rack':[.1,.1,.4,.4]})
            f.write_bytes(b'\0\0\0\x20ftypisom'+b'incomplete')
            with self.assertRaises(vision.VisionError):pilot.analyze(f,{'rack':[.1,.1,.4,.4]})

    def test_cancelled_never_quiet(self):
        stop=Event();stop.set()
        with self.assertRaises(vision.VisionError):pilot.analyze(APP/'samples/product-test.mp4',{'rack':[.1,.1,.4,.4]},stop=stop)

    def test_no_foreign_class_mapping(self):
        self.assertEqual(tuple(weights()['classes']),KINDS)
        self.assertEqual(KINDS[5],'bag')

    def test_calibration(self):
        with self.assertRaises(ValueError):pilot.Engine({'a':[0,0,.3,.3]},[.2,.1,.3,.3])
        with self.assertRaises(ValueError):pilot.Engine({'a':[0,0,.3,.3]},boundary=[.9,.1,.3,.3])
        with self.assertRaises(ValueError):pilot.Engine({'a':[0,0,.01,.3]})

    def test_actual_cli(self):
        with tempfile.TemporaryDirectory(dir=APP) as td:
            dest=Path(td)/'result'
            out=track_clips.run_pilot(APP/'samples/product-test.json',dest)
            self.assertFalse(out['verified'] or out['notifications'] or out['pose'])
            self.assertEqual(out['events'],json.loads((dest/'tracks.json').read_text())['events'])
            with self.assertRaises(ValueError):track_clips.run_pilot(APP/'samples/product-test.json',dest)

    def test_multiview_and_gap(self):
        a=dict(source='A',geometry_id='p',unique=True,visible=True,start=0,destination='B')
        self.assertIsNone(item_fusion.pilot_pair(a,a,clock_delta=.15,common_shelves=['A','B']))
        self.assertIsNone(item_fusion.pilot_pair(a,dict(a,unique=False),clock_delta=0,common_shelves=['A','B']))
        self.assertIsNone(item_fusion.pilot_pair(a,dict(a,destination='A'),clock_delta=0,common_shelves=['A','B'])['destination'])
        self.assertTrue(reacquire.pilot_unique([.92,.5],.2))
        self.assertFalse(reacquire.pilot_unique([.92,.9],.2))
        self.assertFalse(reacquire.pilot_unique([.92,.5],.4))

    def test_reference_problems_kept(self):
        truth={r['case']:r for r in read(KIT/'evidence/results.csv')}
        for i in ['C01','C02']:self.assertEqual((truth[i]['label'],truth[i]['alert']),('yes','0'))
        for i in ['C03','C04','C20']:self.assertEqual((truth[i]['label'],truth[i]['alert']),('no','1'))
        self.assertEqual(truth['C06']['placement'],'shelf')
        for i in ['C09','C10']:self.assertIn('Six',truth[i]['note'])

    def test_reference_gaps_are_reported(self):
        path=APP/'pilot_evidence/candidate'
        if not path.exists():self.skipTest('No packaged evidence')
        results={r['case']:r for r in read(path/'windows.csv')}
        self.assertEqual(len(results),69)
        findings=json.loads((APP/'pilot_evidence/incident_audit.json').read_text())
        self.assertEqual(findings['C06']['expected_source'],'Right')
        self.assertEqual(findings['C20']['expected_lifts'],0)
        for key in ('C01','C02','C03','C04','C06','C09','C10','C20'):
            actual=json.loads((path/(key+'.json')).read_text())
            self.assertEqual(len(findings[key]['proposals']),int(results[key]['pickups']))
            self.assertEqual(findings[key]['proposals'],[e['source'] for e in actual['events'] if e['kind']=='pickup'])
            if key in ('C09','C10'):
                self.assertEqual(findings[key]['expected_motions'],6)
                self.assertFalse(findings[key]['count_and_source_match'])
            self.assertEqual(results[key]['review'],'0')

    def test_no_response_to_shelf_motion_alone(self):
        e=pilot.Engine({'A':[.05,.08,.27,.60],'B':[.74,.08,.25,.60]})
        for t,frame in fixture(31,5):e.step(t,frame)
        self.assertFalse(e.finish(3)['events'])

    def test_lift_on_different_shelf(self):
        e=pilot.Engine({'A':[.05,.08,.27,.60],'B':[.74,.08,.25,.60]})
        for t,frame in fixture(31,0):e.step(t,frame)
        r=e.finish(3)
        self.assertEqual([v['kind'] for v in r['events']],['pickup','shelf'])
        self.assertEqual(r['events'][-1]['destination'],'B')
        self.assertEqual(r['tracks'][0]['track_id'],r['events'][-1]['item_id'])
        self.assertTrue(all(not a['verified'] for a in r['events']))
