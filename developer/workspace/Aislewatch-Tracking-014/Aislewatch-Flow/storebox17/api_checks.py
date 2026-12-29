"""Run only against the separately built preview. No camera connection."""
import os,tempfile,unittest,sqlite3
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from edge.app import create_app
from storebox17 import adapter
from cryptography.fernet import Fernet
from contextlib import ExitStack

class SetupChecks(unittest.TestCase):
    def setUp(self):
        self.s=ExitStack()
        self.addCleanup(self.s.close)
        self.s.enter_context(patch.dict(os.environ,{}))
        for k in list(os.environ):
            if k.startswith('AISLEWATCH_'):os.environ.pop(k)
        self.home=Path(self.s.enter_context(tempfile.TemporaryDirectory()))
        assert Path(adapter.__file__).resolve().parents[1]==Path.cwd()
        self.mock=self.s.enter_context(patch.object(adapter,'read_sample',return_value={'preview':'demo','frames':3}))
        self.app=create_app(self.home)
        self.c=self.s.enter_context(TestClient(self.app,base_url="http://127.0.0.1:8765",headers={"X-Aislewatch":"1","Origin":"http://127.0.0.1:8765"}))
        self.input={'host':'192.168.12.9','kind':'dahua','username':'testcamera','password':'dummy-passphrase','channel':2}
    def post(self,action,data):
        r=self.c.post('/api/setup/video/'+action,json=data)
        self.assertNotIn('dummy-passphrase',r.text)
        self.assertNotIn('rtsp://',r.text)
        return r
    def owner(self):
        r=self.c.post('/api/setup',json=dict(username='owner',password='only for test!',store='test',name='local test'))
        self.assertEqual(r.status_code,200)
    def test_unauthorized(self):
        self.assertEqual(self.post('test',self.input).status_code,401)
        self.owner()
        person=dict(username='reader',password='test password!',role='reviewer',name='Test')
        self.assertEqual(self.c.post('/api/team',json=person).status_code,200)
        self.c.post('/api/logout')
        self.assertEqual(self.c.post('/api/login',json={k:person[k] for k in ('username','password')}).status_code,200)
        for action in ('save','test','profiles'):self.assertEqual(self.post(action,self.input).status_code,403)
        self.mock.assert_not_called()
    def test_save_confirmed_only(self):
        self.owner()
        self.assertEqual(self.post('save',dict(name='Test',ticket='forged')).status_code,422)
        ticket=self.post('test',self.input).json()['ticket']
        self.assertEqual(self.post('save',dict(name='Test',ticket=ticket,zone=[1,1,1,1])).status_code,422)
        p=dict(name='Test',ticket=ticket,zone=[.25,.25,.55,.5])
        r=self.post('save',p)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()['status'],'paused')
        self.assertFalse(r.json()['enabled'])
        self.assertEqual(r.json()['zone'],p['zone'])
        self.assertFalse(self.app.state.workers.jobs)
        self.assertEqual(self.post('save',p).status_code,422)
        p['ticket']=self.post('test',self.input).json()['ticket']
        self.assertEqual(self.post('save',p).status_code,409)
        self.assertNotIn('dummy-passphrase',self.c.get('/api/state').text+self.c.get('/api/audit').text)
        con=sqlite3.connect(self.home/'edge.sqlite3')
        try:rows=list(con.execute("select uri from cameras"))
        finally:con.close()
        self.assertEqual(len(rows),1)
        self.assertNotIn(b'dummy-passphrase',rows[0][0])
        self.assertEqual(Fernet((self.home/'camera.key').read_bytes()).decrypt(rows[0][0]).decode(),adapter.resolve(self.input))
    def test_no_legacy_bypass(self):
        self.owner()
        self.assertEqual(self.c.post('/api/cameras',json={'name':'private','url':'rtsp://192.168.1.20/path'}).status_code,409)
        self.assertEqual(self.post('test',{**self.input,'host':'127.0.0.1'}).status_code,422)
        self.assertEqual(self.c.post('/api/setup/video/test',headers={'Origin':'https://elsewhere.invalid'},json=self.input).status_code,403)
        self.mock.assert_not_called()
    def test_multi_channel(self):
        self.owner()
        for i in (1,2,3):
            ticket=self.post('test',{**self.input,'channel':i}).json()['ticket']
            self.assertEqual(self.post('save',{'name':f'channel {i}','ticket':ticket}).status_code,200)
        self.assertEqual(len(self.c.get('/api/state').json()['cameras']),3)
        self.assertFalse(self.app.state.workers.jobs)
    def test_errors_redacted(self):
        self.owner()
        self.mock.side_effect=OSError('rtsp://testcamera:dummy-passphrase@192.168.12.9')
        self.assertEqual(self.post('test',self.input).status_code,422)
        self.assertEqual(self.c.get('/api/state').json()['cameras'],[])

class Restart(unittest.TestCase):
    def test_restart_does_not_resume(self):
        from edge.db import stamp
        with tempfile.TemporaryDirectory() as home,patch.dict(os.environ,{}):
            for k in list(os.environ):
                if k.startswith('AISLEWATCH_'):os.environ.pop(k)
            app=create_app(home)
            with TestClient(app):
                pass
            store=app.state.storage
            with store.open(True) as db:
                db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,focus,live,enabled,status,created_at,updated_at,analysis)
                VALUES('a','test','bench',?,'[0,0,1,1]',50,'all',1,1,'online',?,?,'standard')""",
                           (store.cipher.encrypt(b'no-input'),stamp(),stamp()))
            second=create_app(home)
            with patch.object(second.state.workers,'launch') as launch,TestClient(second):
                with store.open() as db:self.assertEqual(tuple(db.execute("SELECT enabled,status FROM cameras").fetchone()),(0,'paused'))
                launch.assert_not_called()
    def test_old_folder_refused(self):
        with tempfile.TemporaryDirectory() as home:
            db=Path(home)/'edge.sqlite3'
            db.write_bytes(b'old experimental database')
            with self.assertRaises(RuntimeError),TestClient(create_app(home)):pass
            self.assertEqual(db.read_bytes(),b'old experimental database')
