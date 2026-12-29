"""Reserve room before the parser can spool. Single process, optional local adapter."""
from contextlib import contextmanager
import os,shutil,tempfile,threading
from pathlib import Path
from starlette.middleware import Middleware
from starlette.responses import JSONResponse

FLOOR=512*1024**2
LIMIT=256*1024**2+32768

class LowSpace(Exception):pass

class Budget:
    def __init__(self,measure):
        self._measure=measure
        self._lock=threading.Lock()
        self._reserved=0
    @property
    def active_bytes(self):
        with self._lock:return self._reserved
    @contextmanager
    def hold(self,n):
        if type(n)!=int or not 0<n<=LIMIT:raise ValueError('invalid request size')
        with self._lock:
            try:
                spool,work,shared=self._measure()
            except (TypeError,ValueError,OSError,OverflowError):
                raise LowSpace() from None
            if type(spool)!=int or type(work)!=int or type(shared)!=bool or min(spool,work)<0:raise LowSpace()
            # Treat every outstanding import as unallocated even while bytes are landing.
            # Reserving two copies also covers the copy window before the spool closes.
            charge=(n+self._reserved)*(2 if shared else 1)
            if min(spool,work)<FLOOR+charge:raise LowSpace()
            self._reserved+=n
        try:yield
        finally:
            with self._lock:self._reserved-=n

def measured(work):
    def check():
        roots=(Path(tempfile.gettempdir()).resolve(strict=True),Path(work).resolve(strict=True))
        if not all(p.is_dir() for p in roots):raise LowSpace()
        free=[shutil.disk_usage(p).free for p in roots]
        # Mount aliases and thin provisioning can hide a shared allocation pool.
        # Always reserve both copies unless the deployment has a verified topology.
        return free[0],free[1],True
    return check

def length(headers):
    sizes=[]
    for key,val in headers:
        if key.lower()==b'transfer-encoding':raise ValueError()
        if key.lower()==b'content-length':sizes.append(val)
    if len(sizes)!=1 or not 1<=len(sizes[0])<=12 or not sizes[0].isdigit():raise ValueError()
    n=int(sizes[0])
    if not 0<n<=LIMIT:raise ValueError()
    return n

class BeforeSpool:
    def __init__(self,app,budget):
        self.app=app
        self.budget=budget
    async def __call__(self,scope,receive,send):
        if (scope['type']!='http' or scope['method']!='POST' or scope['path'].rstrip('/')!='/api/upload'):
            return await self.app(scope,receive,send)
        async def stop(code):
            response=JSONResponse({'detail':'Import requires a bounded body and room for both copies.'},status_code=code,
                                  headers={'Cache-Control':'no-store'})
            await response(scope,receive,send)
        try:n=length(scope['headers'])
        except ValueError:return await stop(413)
        started=False
        async def bounded():
            nonlocal seen,done
            part=await receive()
            if part['type']=='http.request':
                size=len(part.get('body',b''))
                if done or seen+size>n:raise ValueError('size mismatch')
                seen+=size
                done=not part.get('more_body',False)
                if done and seen!=n:raise ValueError('truncated body')
            return part
        seen=0;done=False
        try:
            with self.budget.hold(n):
                started=True
                return await self.app(scope,bounded,send)
        except LowSpace:
            if started:raise
            return await stop(507)

def attach(api,budget):
    """Append inside the owner's existing local_access check before starting the app."""
    m=api.user_middleware
    if (api.middleware_stack is not None or any(x.cls==BeforeSpool for x in m)
        or not any(getattr(x.kwargs.get('dispatch'),'__name__','')=='local_access' for x in m)):
        raise RuntimeError('Expected original dashboard middleware before startup')
    m.append(Middleware(BeforeSpool,budget=budget))
