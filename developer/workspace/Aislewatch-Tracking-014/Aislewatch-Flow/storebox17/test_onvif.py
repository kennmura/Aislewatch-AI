import unittest
from unittest.mock import patch
from storebox17 import onvif,adapter

def reply(cmd,content):
    return (f'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>'
            f'<{cmd}Response>{content}</{cmd}Response></s:Body></s:Envelope>').encode()
class MediaChecks(unittest.TestCase):
    def setUp(self):
        self.d=dict(kind="onvif",host="10.0.2.5",service_port=8000,profile="p2",username="local",password="password-strict")
        self.media='http://10.0.2.5:8000/media'
        self.stream='rtsp://10.0.2.5:554/track2'
        self.ttl='PT0S'
        self.p=patch.object(onvif,'post',side_effect=self.rpc)
        self.post=self.p.start()
        self.addCleanup(self.p.stop)
    def rpc(self,p,body,action,deadline):
        self.assertNotIn(b'password-strict',body)
        cmd=action.rsplit('/',1)[1]
        if cmd=='GetCapabilities':
            return reply(cmd,f'<Capabilities><Media><XAddr>{self.media}</XAddr></Media></Capabilities>')
        self.assertEqual(p.path,'/media')
        if cmd=='GetProfiles':
            return reply(cmd,'<Profiles token="p2"><Name>Low</Name><VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>640</Width><Height>360</Height></Resolution></VideoEncoderConfiguration></Profiles>')
        self.assertEqual(cmd,'GetStreamUri')
        self.assertIn(b'<m:ProfileToken>p2',body)
        return reply(cmd,'<MediaUri><Uri>'+self.stream+'</Uri><InvalidAfterConnect>false</InvalidAfterConnect><InvalidAfterReboot>false</InvalidAfterReboot><Timeout>'+self.ttl+'</Timeout></MediaUri>')
    def test_expiring_stream(self):
        self.ttl='PT60S'
        with self.assertRaises(ValueError):adapter.resolve(self.d)
    def test_profiles(self):
        self.assertEqual(onvif.profiles(self.d),[dict(token='p2',label='Low H264 640×360')])
        self.assertEqual(adapter.resolve(self.d),'rtsp://local:password-strict@10.0.2.5:554/track2')
    def test_no_forwarding(self):
        for u in ['http://10.0.2.6/media','http://localhost/','http://admin@10.0.2.5/media','file:///video']:
            self.media=u
            with self.assertRaises(ValueError):onvif.profiles(self.d)
        self.assertEqual(self.post.call_count,4)
    def test_no_http_downgrade(self):
        with self.assertRaises(ValueError):onvif.profiles(dict(self.d,tls=True))
    def test_no_retargeting(self):
        for u in ['rtsp://10.1.0.5/','rtsp://bad@10.0.2.5/','rtsp://example.com/']:
            self.stream=u
            with self.assertRaises(ValueError):adapter.resolve(self.d)
    def test_untrusted_xml(self):
        for x in [b'<bad>',b'a'*600000,b'<!DOCTYPE a><a/>']:
            with patch.object(onvif,'post',return_value=x),self.assertRaises(ValueError):onvif.profiles(self.d)
