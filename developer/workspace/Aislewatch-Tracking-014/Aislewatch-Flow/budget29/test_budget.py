import unittest,asyncio,threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from .budget import Budget,FLOOR,LIMIT,LowSpace,length,BeforeSpool,attach,measured

class Limits(unittest.TestCase):
    def test_duplicate_unknown(self):
        for headers in [[],[(b'Content-Length',b'1'),(b'content-length',b'1')],
                        [(b'content-length',b'1'),(b'transfer-encoding',b'chunked')]]:
            with self.assertRaises(ValueError):length(headers)
        for n in [b'0',b' 1',b'1.2',b'-1',str(LIMIT+1).encode()]:
            with self.assertRaises(ValueError):length([(b'content-length',n)])
    def test_unmeasured(self):
        for answer in [None,(False,True,True),(10**12,10**12,1),(10**12,FLOOR,False)]:
            with self.assertRaises(LowSpace):
                with Budget(lambda:answer).hold(1):self.fail()
        with self.assertRaises(LowSpace):
            with Budget(measured('no_such_spool_fixture_29')).hold(2):self.fail()
    def test_shared_and_split(self):
        for factor in [1,2]:
            for offset in [-1,0,1]:
                free=FLOOR+factor*100+offset
                budget=Budget(lambda:(free,free,factor==2))
                try:
                    with budget.hold(100):
                        self.assertGreaterEqual(offset,0)
                        self.assertEqual(budget.active_bytes,100)
                except LowSpace:self.assertLess(offset,0)
                self.assertEqual(budget.active_bytes,0)
    def test_parallel(self):
        gate=threading.Barrier(8)
        budget=Budget(lambda:(FLOOR+600,FLOOR+600,True))
        def hold(_):
            try:
                with budget.hold(100):
                    gate.wait(timeout=5)
                    return 1
            except LowSpace:
                gate.wait(timeout=5)
                return 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(hold,range(8))),3)
        self.assertEqual(budget.active_bytes,0)
    def test_cancel_and_mismatch(self):
        budget=Budget(lambda:(FLOOR+600,FLOOR+600,True))
        for n in [0,3,4]:
            async def request():return {'type':'http.request','body':b'x'*n}
            async def app(scope,recv,send):
                await recv()
                raise asyncio.CancelledError()
            scope=dict(type='http',path='/api/upload',method='POST',headers=[(b'content-length',b'3')])
            with self.assertRaises(asyncio.CancelledError if n==3 else ValueError):
                asyncio.run(BeforeSpool(app,budget)(scope,request,None))
            self.assertEqual(budget.active_bytes,0)

class Dashboard(unittest.TestCase):
    def test_before_parser(self):
        from storefix19.before import scratch,credentials,client
        from starlette.formparsers import MultiPartParser
        old=MultiPartParser.parse
        for guarded in [False,True]:
            measure=[];parsed=[]
            def probe():
                measure.append(True)
                return FLOOR,FLOOR,True
            budget=Budget(probe)
            async def count(p):
                parsed.append(True)
                return await old(p)
            with scratch() as home:
                from edge.app import create_app,MAX_BYTES
                self.assertEqual(LIMIT,MAX_BYTES+32768)
                api=create_app(home)
                if guarded:
                    attach(api,budget)
                    with self.assertRaises(RuntimeError):attach(api,budget)
                workers=api.state.workers
                with patch.object(workers,'startup'),patch.object(workers,'launch') as launch,client(api) as c:
                    body={'file':('fixture.txt',b'x'*128,'application/octet-stream')}
                    with patch.object(MultiPartParser,'parse',count):
                        self.assertEqual(c.post('/api/upload',files=body).status_code,401)
                        self.assertFalse(parsed or measure)
                        auth=c.post('/api/setup',json=dict(credentials('owner'),store='Local',demo=False))
                        self.assertEqual(auth.status_code,200)
                        # Deliberately omit required camera name. No import or recording is possible.
                        res=c.post('/api/upload',files=body)
                        self.assertEqual(res.status_code,507 if guarded else 422)
                        self.assertEqual(len(parsed),0 if guarded else 1)
                        self.assertEqual(len(measure),int(guarded))
                        if guarded:
                            self.assertNotIn(str(home),res.text)
                            self.assertEqual(res.headers['cache-control'],'no-store')
                            budget._measure=measured(api.state.storage.work)
                            self.assertEqual(c.post('/api/upload',files=body).status_code,422)
                            self.assertEqual(len(parsed),1)
                        self.assertFalse(launch.called)
                        self.assertEqual(budget.active_bytes,0)
                        self.assertFalse(any(api.state.storage.work.iterdir()))
