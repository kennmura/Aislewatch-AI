"""Only generated frames on loopback. No physical cameras or external services."""
from pathlib import Path
import json,os,socket,sys,tempfile,threading,time,unittest,shutil,subprocess
from unittest.mock import patch
from types import SimpleNamespace

from edge import vision,flow
from edge.db import Storage,stamp
from edge.workers import Supervisor
from storebox17.adapter import read_sample
from storebox17.routes import Tickets
from cryptography.fernet import Fernet

APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP/'tests'))
from test_vision_rtsp import serve,nals,SAMPLE

def simulated_camera(units,n=1):
    listener=socket.socket()
    listener.settimeout(18)
    listener.bind(('127.0.0.1',0))
    listener.listen(2)
    address='rtsp://127.0.0.1:'+str(listener.getsockname()[1])+'/feed'
    def stream():
        with listener:
            for _ in range(n):
                try:serve(listener,units)
                except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
    thread=threading.Thread(target=stream,daemon=True)
    thread.start()
    return address,thread

class TicketChecks(unittest.TestCase):
    def test_binding_expiry_and_replay(self):
        tickets=Tickets(SimpleNamespace(cipher=Fernet(Fernet.generate_key())))
        secret="rtsp://owner:secret@192.168.1.1/test"
        signed=tickets.new('owner',secret)
        self.assertNotIn('secret',str(tickets.tickets))
        with self.assertRaises(ValueError):tickets.consume('second',signed)
        self.assertEqual(tickets.consume('owner',signed),secret)
        with self.assertRaises(ValueError):tickets.consume('owner',signed)
        expired=tickets.new('owner',secret)
        with patch('storebox17.routes.time.monotonic',return_value=time.monotonic()+181),self.assertRaises(ValueError):
            tickets.consume('owner',expired)

@patch.dict(os.environ,AISLEWATCH_POSE_MODEL='',AISLEWATCH_PHONE_ENABLED='0')
class ReaderChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.units=nals()
    def test_preview_loopback(self):
        # Direct reader only. The owner's public routes must refuse 127.0.0.1.
        address,server=simulated_camera(self.units)
        preview=read_sample(address)
        self.assertTrue(preview['preview'].startswith('/9j/'))
        self.assertEqual(preview['frames'],3)
        server.join(5)
        self.assertFalse(server.is_alive())
    def test_two_recorder_channels_and_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage=Storage(tmp)
            storage.initialize()
            with storage.open(True) as db:flow.migrate(db)
            sup=Supervisor(storage)
            sources=[simulated_camera(self.units,2),simulated_camera(self.units,1)]
            rows=[]
            with storage.open(True) as db:
                for i,uri in enumerate([s[0] for s in sources]+[None]):
                    now=stamp()
                    db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,focus,live,enabled,status,created_at,updated_at,analysis)
                            VALUES(?,?,?,?,?,50,'all',?,1,'connecting',?,?,'standard')""",
                            (str(i),'channel '+str(i),'bench',storage.cipher.encrypt(uri.encode()) if uri else None,
                             '[0,0,1,1]',int(uri is not None),now,now))
                    rows.append(db.execute("SELECT * FROM cameras WHERE id=?",(str(i),)).fetchone())
            upload=storage.work/'upload-local'
            shutil.copyfile(SAMPLE,upload)
            # Launch just these jobs. No background service or actual notifications.
            try:
                with patch.object(sup.phone,'wake') as phone,patch.object(sup.alerts,'emit'):
                    for row in rows:sup.launch(row,None if row['live'] else upload)
                    end=time.monotonic()+23
                    while time.monotonic()<end:
                        with storage.open() as db:
                            events=list(db.execute('SELECT camera_id,id,kind FROM events ORDER BY camera_id'))
                            if len(events)>=4 and not upload.exists():break
                        time.sleep(.1)
                    self.assertEqual([e[0] for e in events],['0','0','1','2'])
                    self.assertEqual(set(e[2] for e in events),{'shelf_change'})
                    for e in events:
                        name=storage.media/(e[1]+'.mp4')
                        self.assertTrue((storage.media/(e[1]+'.jpg')).is_file())
                        subprocess.run([vision.ffmpeg(),'-nostdin','-v','error','-xerror','-i',str(name),'-f','null','-'],env=vision._env(),check=True)
                    self.assertFalse(upload.exists())
            finally:
                sup.shutdown()
                for _,server in sources:server.join(1)
            self.assertFalse(sup.jobs)
