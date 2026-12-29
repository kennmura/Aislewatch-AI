"""Run Aislewatch locally. Does not create a cloud store or start billing."""
import argparse
import getpass
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent

def check():
    from edge import vision
    from edge.codec import ffmpeg
    exe = ffmpeg()
    print("Video engine:", subprocess.check_output([exe, "-version"], text=True, env=vision._env()).splitlines()[0])
    fmt = subprocess.check_output([exe, "-hide_banner", "-demuxers"], text=True, env=vision._env())
    if not all(x in fmt for x in ["rtsp", "concat"]):
        raise RuntimeError("Your FFmpeg build must support RTSP and concat.")
    if os.getenv("AISLEWATCH_POSE_MODEL"):
        print("Experimental pose analysis configured. Checking model…")
    with tempfile.TemporaryDirectory() as td:
        events = []
        vision.run(str(ROOT / "samples/shelf-test.mp4"), False, [0,0,1,1], 50,
                   Path(td), threading.Event(), lambda *_:None, events.append, lambda *_:None)
        if len(events) != 1 or events[0]["kind"] != "shelf_change":
            raise RuntimeError("Detector self-test failed. Check your FFmpeg build and optional pose settings.")
        subprocess.run([exe, "-v","error","-xerror","-i",str(events[0]["clip"]),"-f","null","-"], check=True, env=vision._env())
        print("Self-test passed. Detected one synthetic shelf change and decoded the saved clip.")
    if not (ROOT / "web" / "index.html").is_file():
        raise RuntimeError("Extract the whole package first.")

def phone_app():
    """Collect an optional linked destination for one interactive run."""
    from edge.app import create_app
    from edge.phone import owner_origin
    if not sys.stdin.isatty():
        raise RuntimeError("Open an interactive terminal to enter the phone settings.")
    print("Owner phone setup for this run only. See docs/PHONE.md before continuing.")
    print("Starting enables alerts for live events. Pushover receives a private link and generic text.")
    print("Use only the intended owner's private account and a verified private HTTPS viewer.")
    try:
        origin = owner_origin(input("Private viewer address (https://host) > ").strip())
        if not origin:
            raise RuntimeError("Check the private HTTPS address in docs/VIEWER.md.")
        device = input("Device name (blank sends to every device on that account) > ").strip()
        settings = dict(AISLEWATCH_PHONE_ENABLED="1", AISLEWATCH_OWNER_URL=origin,
                        AISLEWATCH_PUSHOVER_DEVICE=device,
                        AISLEWATCH_PUSHOVER_TOKEN=getpass.getpass("Pushover application token > ").strip(),
                        AISLEWATCH_PUSHOVER_USER=getpass.getpass("Owner's Pushover user key > ").strip())
    except (EOFError, KeyboardInterrupt):
        raise RuntimeError("Setup canceled.") from None
    previous = {k:os.environ.get(k) for k in settings}
    try:
        os.environ.update(settings)
        application = create_app()
    finally:
        for name,value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if not application.state.workers.phone.configured:
        raise RuntimeError("Phone details are incomplete or invalid. No test sent.")
    print("Phone settings loaded. Verify receipt in Notifications using Send phone test.")
    return application


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="Run detector and playback checks without starting a server")
    p.add_argument("--phone", action="store_true", help="Prompt privately for a linked Pushover destination for this run")
    p.add_argument("--no-browser",action="store_true")
    p.add_argument("--port",default=8765,type=int)
    opt=p.parse_args()
    if not 1024 <= opt.port <= 65535:
        p.error("Choose a port between 1024 and 65535.")
    check()
    if opt.check:
        return
    import uvicorn
    if opt.phone:
        app = phone_app()
    else:
        from edge.app import app
    for k in ("AISLEWATCH_PUSHOVER_USER", "AISLEWATCH_PUSHOVER_TOKEN", "AISLEWATCH_POS_TOKEN"):
        os.environ.pop(k, None)
    home=app.state.storage.home
    if home.is_relative_to(ROOT):
        raise RuntimeError("Choose a private AISLEWATCH_HOME outside the extracted application.")
    url=f"http://127.0.0.1:{opt.port}/"
    cfg=uvicorn.Config(app,host="127.0.0.1",port=opt.port,access_log=False,proxy_headers=False,workers=1,
                       timeout_graceful_shutdown=4)
    service=uvicorn.Server(cfg)
    def open_when_ready():
        for _ in range(200):
            if service.started:
                webbrowser.open(url)
                return
            if service.should_exit:
                return
            threading.Event().wait(.1)
    if not opt.no_browser:
        threading.Thread(target=open_when_ready,daemon=True).start()
    print("Store dashboard:",url,"\nKeep this window open. Use Ctrl+C to stop monitoring.", flush=True)
    service.run()
    if not service.started:
        return 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ImportError, subprocess.SubprocessError) as exc:
        print("Startup check failed:",exc,file=sys.stderr)
        print("See README.md for installation and recovery.",file=sys.stderr)
        sys.exit(1)
