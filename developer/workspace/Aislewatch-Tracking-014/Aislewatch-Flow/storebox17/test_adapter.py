import unittest, os, threading
from unittest.mock import patch
from storebox17 import adapter as a

class CameraChecks(unittest.TestCase):
    def setUp(self):
        self.device=dict(host="192.168.12.9",port=554,channel=3,stream="sub",username="cam",password="a#@:'/?")
    def test_presets(self):
        for preset,path in [('hikvision','/Streaming/channels/302'),('reolink','/Preview_03_sub'),('axis','/axis-media/media.amp?camera=3&audio=0'),('dahua','/cam/realmonitor?channel=3&subtype=1')]:
            self.assertEqual(a.resolve(dict(self.device,kind=preset)),"rtsp://cam:a%23%40%3A%27%2F%3F@192.168.12.9:554"+path)
    def test_custom_main(self):
        d=dict(self.device,stream="main",kind="custom",path="/private/stream?hd=1")
        self.assertTrue(a.resolve(d).endswith(d["path"]))
        self.assertTrue(a.resolve(dict(d,kind="hikvision")).endswith("/301"))
    def test_banned(self):
        for value in ['127.0.0.1','localhost','::1','example.com','8.8.8.8','169.254.169.254','10.2.1.1@host','192.168.1.1:88','10.1.2.3\n']:
            with self.assertRaises(ValueError):a.resolve(dict(self.device,kind="dahua",host=value))
        for url in ['file:///etc/passwd','rtsp://192.168.1.1/\nfile','rtsp://10.0.0.2/%0a','rtsp://10.0.1.2/abc#d','rtsp://10.0.1.2:65536/feed',"rtsp://10.0.0.1/a'b",'rtsp://user@x@192.168.1.1/test']:
            with self.assertRaises(ValueError):a.resolve(dict(kind="url",url=url))
        for patch_d in [dict(port=0),dict(port=True),dict(channel=0),dict(stream='xxx'),dict(channel=2.8),dict(username='')]:
            with self.assertRaises(ValueError):a.resolve({**self.device,"kind":"hikvision",**patch_d})
    def test_usb(self):
        for platform,device,driver in [('Linux','/dev/video2','v4l2'),('Windows','Logitech C920','dshow')]:
            with patch('platform.system',return_value=platform):
                source=a.resolve(dict(kind='usb',device=device))
                args=a.usb_input(source)
                self.assertIn(driver,args)
                self.assertTrue(args[-1].endswith(device))
                for v in ('/dev/../etc/passwd','http://localhost','file:secret','cam:audio=mic','\n',''):
                    with self.assertRaises(ValueError):a.resolve(dict(kind='usb',device=v))
    def test_safe_errors(self):
        with patch('storebox17.adapter.read_sample',side_effect=RuntimeError("password-123")):
            with self.assertRaises(ValueError) as e:a.probe(dict(self.device,kind='dahua'))
            self.assertNotIn('password',str(e.exception))
    def test_probe_cleanup(self):
        from edge import vision
        closed=[]
        def frames(s,l,stop):
            try:
                for _ in range(10):yield bytes([64])*vision.NBYTES
            finally:closed.append(True)
        with patch('edge.vision._frames',frames):
            r=a.probe(dict(self.device,kind='dahua'))
            self.assertIn('preview',r)
            self.assertNotIn('cam:',str(r))
            self.assertTrue(closed)
    def test_concurrent_probe(self):
        with a.SLOT:
            with self.assertRaises(ValueError):a.probe(dict(self.device,kind='dahua'))
