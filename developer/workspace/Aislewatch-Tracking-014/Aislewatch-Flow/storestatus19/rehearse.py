"""Headless loopback rehearsal on temporary generated stores only."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import uvicorn
from storefix19.before import scratch, client, credentials, hold
from storeguard19.before import add
from .preview import panel


def main():
    with scratch() as home, ExitStack() as stack:
        owner, staff = credentials("owner"), credentials("reviewer")
        seed = panel(home, period=60)
        with client(seed) as c:
            if c.post("/api/setup", json=dict(owner,store="Test fixture",demo=False)).status_code != 200:
                raise RuntimeError("Fixture owner unavailable")
            if c.post("/api/team",json=dict(staff,role="reviewer")).status_code != 200:
                raise RuntimeError("Fixture reviewer unavailable")
            if c.post("/api/logout").status_code != 200:
                raise RuntimeError("Fixture logout failed")
            store = seed.state.storage
            clip, active = add(store, 12, False), add(store, 13, False)
            with store.open(True) as con:
                con.executemany("UPDATE events SET camera_name=? WHERE id=?",
                                [("North aisle",clip.stem), ("Checkout",active.stem)])
        lock = stack.enter_context(ExitStack())
        lock.enter_context(hold(clip))
        app = panel(home, period=60)
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:"+str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app,access_log=False,log_level="error",proxy_headers=False))
        thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        child = None
        try:
            deadline = time.monotonic()+15
            while thread.is_alive() and not server.started and time.monotonic()<deadline:
                time.sleep(.05)
            if not server.started:
                raise RuntimeError("Fixture unavailable")
            signals = home.parent/"signals"
            signals.mkdir()
            script = Path(__file__).with_name("browser.cjs")
            env = {k:v for k,v in os.environ.items() if k.upper() in
                   ("SYSTEMROOT","SYSTEMDRIVE","PATH","TEMP","TMP","NODE_PATH","TEST_CHROMIUM",
                    "USERPROFILE","APPDATA","LOCALAPPDATA","WINDIR","COMSPEC","PATHEXT","PROGRAMFILES")}
            child = subprocess.Popen(["node",str(script),url,str(signals)],env=env,stdin=subprocess.PIPE,
                                     text=True)
            child.stdin.write(json.dumps(dict(owner=owner, staff=staff)))
            child.stdin.close()
            released = restored = False
            deadline = time.monotonic()+85
            while child.poll() is None:
                if time.monotonic()>deadline:
                    raise TimeoutError("Browser rehearsal timed out")
                if not released and (signals/"unlock").exists():
                    assert clip.exists() and app.state.storage.pending()==1
                    lock.close()
                    released = True
                    (signals/"released").touch()
                if released and not restored and (signals/"reintroduce").exists():
                    # An empty queue cannot establish that an old copy never returned.
                    assert not clip.exists() and not clip.with_suffix(".jpg").exists()
                    assert app.state.storage.pending()==0
                    clip.write_bytes(b"generated restored copy")
                    restored=True
                    (signals/"restored").touch()
                time.sleep(.025)
            if child.returncode or not (released and restored):
                raise RuntimeError("Browser assertions failed")
            assert clip.exists() and active.exists()
            assert not app.state.workers.jobs and not app.state.workers.phone.configured
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            server.should_exit=True
            thread.join(15)
            if thread.is_alive() or app.state.workers.maintenance.is_alive():
                raise RuntimeError("Fixture shutdown failed")
    print("Temporary store removed. No camera, delivery or release. NO-GO.")


if __name__=="__main__":
    main()
