"""Exercise broken transfers using a temporary 128-byte multipart payload."""
import unittest,asyncio,tempfile
from pathlib import Path
from unittest.mock import patch
from starlette.requests import Request,ClientDisconnect
from .budget import Budget,BeforeSpool,FLOOR

class Multipart(unittest.TestCase):
    def exercise(self,mode):
        budget=Budget(lambda:(FLOOR+4096,FLOOR+4096,True))
        with tempfile.TemporaryDirectory() as scratch:
            refs=[]
            def spooled(*args,**kwargs):
                f=tempfile.SpooledTemporaryFile(max_size=32,dir=scratch)
                refs.append(f)
                return f
            first=(b'--fixed\r\nContent-Disposition: form-data; name="file"; filename="tiny.dat"\r\n'
                   b'Content-Type: application/octet-stream\r\n\r\n'+b'x'*128)
            last=b'\r\n--fixed--\r\n'
            expected=len(first)+len(last)
            chunks=0
            async def recv():
                nonlocal chunks
                chunks+=1
                if chunks==1:return dict(type='http.request',body=first,more_body=True)
                self.assertEqual(budget.active_bytes,expected)
                self.assertEqual(len(refs),1)
                self.assertTrue(refs[0]._rolled)
                if mode=='cancel':raise asyncio.CancelledError()
                if mode=='disconnect':return dict(type='http.disconnect')
                if mode=='io':raise OSError('fixture')
                return dict(type='http.request',body={'short':last[:-1],'long':last+b'!','ok':last}[mode],more_body=False)
            async def parse(scope,receive,send):
                request=Request(scope,receive)
                async with request.form() as form:
                    self.assertEqual(mode,'ok')
                    self.assertEqual(await form['file'].read(),b'x'*128)
            info=dict(type='http',method='POST',path='/api/upload',headers=[
                (b'content-type',b'multipart/form-data; boundary=fixed'),(b'content-length',str(expected).encode())])
            with patch('starlette.formparsers.SpooledTemporaryFile',spooled):
                work=BeforeSpool(parse,budget)(info,recv,None)
                if mode=='ok':asyncio.run(work)
                else:
                    err={'cancel':asyncio.CancelledError,'disconnect':ClientDisconnect,'io':OSError,'short':ValueError,'long':ValueError}[mode]
                    with self.assertRaises(err):asyncio.run(work)
            self.assertEqual(len(refs),1)
            self.assertTrue(refs[0].closed)
            self.assertEqual(budget.active_bytes,0)
            self.assertFalse(any(Path(scratch).iterdir()))
    def test_cancel_spilled(self):self.exercise('cancel')
    def test_reject_short(self):self.exercise('short')
    def test_reject_long(self):self.exercise('long')
    def test_disconnect(self):self.exercise('disconnect')
    def test_io(self):self.exercise('io')
    def test_valid(self):self.exercise('ok')
