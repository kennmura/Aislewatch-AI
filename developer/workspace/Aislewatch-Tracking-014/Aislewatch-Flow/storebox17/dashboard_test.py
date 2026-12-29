"""Start an isolated instance of the built store app, never a physical camera."""
import os,sys,socket,tempfile,time,threading,subprocess
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
from edge.app import create_app
from edge import vision
from storebox17 import adapter,onvif
import uvicorn
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'tests'))
from test_reader import simulated_camera,nals,SAMPLE
def run(screen):
    expected='rtsp://bench:fixture-only@192.168.12.9:554/Streaming/channels/302'
    assert Path(vision.__file__).resolve().parent.parent==Path.cwd()
    units=nals()
    seen=[]
    original=adapter.read_sample
    def video(src):
        if src!=expected:raise ValueError('Unexpected fixture')
        address,server=simulated_camera(units)
        result=original(address)
        server.join(5)
        seen.append(result['frames'])
        return result
    with ExitStack() as stack:
        home=stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch.dict(os.environ,{}))
        for k in list(os.environ):
            if k.startswith('AISLEWATCH_'):os.environ.pop(k)
        stack.enter_context(patch.object(adapter,'read_sample',video))
        stack.enter_context(patch.object(onvif,'profiles',return_value=[dict(token='p2',label='Synthetic substream')]))
        sock=stack.enter_context(socket.socket())
        sock.bind(('127.0.0.1',0))
        server=uvicorn.Server(uvicorn.Config(create_app(home),log_level='error',access_log=False,proxy_headers=False))
        t=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
        t.start()
        try:
            for _ in range(250):
                if server.started:break
                time.sleep(.04)
            if not server.started:raise RuntimeError('Server failed to start')
            subprocess.run(['node',str(Path(__file__).with_name('dashboard.cjs')),'http://127.0.0.1:'+str(sock.getsockname()[1]),str(SAMPLE),screen],check=True,timeout=90)
            assert seen==[3,3]
        finally:
            server.should_exit=True
            t.join(15)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else '')
