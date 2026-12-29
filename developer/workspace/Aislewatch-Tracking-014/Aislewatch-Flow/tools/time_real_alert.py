"""Measure a real recorded interaction over paced, local RTSP and HTTP.

From the development package use:
    python -m tools.time_real_alert /private/footage --models /private/models --repeat 3

Requires the authorized MNNIT actors/shoplifting/shoplifting-16.mp4 recording.
The camera, store and authenticated client are local and disposable. Only the
push provider is mocked. Stream receipt is measured before any rendering.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import uvicorn

from edge import setup_models, vision
from edge.app import create_app
from edge.behavior import Behavior
from edge.phone import Phone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests"))
from test_owner_timing import loopback_camera
from test_vision_rtsp import serve

ZONE = [0.535, 0.34, 0.24, 0.56]
CLOCK = time.perf_counter


def access_units(source):
    # Convert the original 30 fps recording to a 15 fps H.264 substream.
    # No insertion, scene composition or motion synthesis.
    data = subprocess.check_output(["ffmpeg", "-v","error","-protocol_whitelist","file",
        "-format_whitelist","mov,mp4,m4a,3gp,3g2,mj2", "-i",str(source),"-an","-r","15",
        "-c:v","libx264","-threads","1","-crf","13","-preset","ultrafast",
        "-x264-params","bframes=0:keyint=15:aud=1:slice-max-size=20000",
        "-f","h264","pipe:1"], timeout=60, env=vision._env())
    units = [u for u in re.split(b"\x00\x00\x00?\x01",data) if u]
    count = sum((u[0]&31)==9 for u in units)
    if not 152 <= count <= 155:
        raise RuntimeError("Unexpected frame count for the target recording.")
    return units, count


def stream_events(response):
    deadline = CLOCK()+60
    name, payload = "", ""
    for line in response.iter_lines():
        if CLOCK()>deadline:
            raise TimeoutError("No immediate owner alert.")
        if line.startswith("event:"):
            name=line[6:].strip()
        elif line.startswith("data:"):
            payload=line[5:].strip()
        elif not line and name:
            yield CLOCK(), name, json.loads(payload)
            name,payload="",""


def replay(client, storage, units, count, decisions, posts):
    sent = []
    def pace(index):
        if sent:
            time.sleep(max(0, sent[0] + index/15 - CLOCK()))
        sent.append(CLOCK())

    with socket.socket() as listener, client.stream("GET","/api/alerts") as stream:
        stream.raise_for_status()
        inbox=stream_events(stream)
        if next(inbox)[1]!="ready":
            raise RuntimeError("Owner subscription did not open.")
        listener.bind(("127.0.0.1",0))
        listener.settimeout(40)
        listener.listen(1)
        cid=loopback_camera(storage,listener)
        with storage.open(True) as db:
            db.execute("""UPDATE cameras SET name='Staged',analysis='interaction',focus='all',zone=?
                          WHERE id=?""",(json.dumps(ZONE),cid))
        camera=threading.Thread(target=serve,args=(listener,units,pace),daemon=True)
        camera.start()
        try:
            client.post(f"/api/cameras/{cid}/start").raise_for_status()
            received, _, alert = next(item for item in inbox if item[1]=="alert" and
                                      item[2].get("urgency")=="immediate")
            eid=alert["id"]
            clip=client.get(f"/api/events/{eid}/clip").raise_for_status()
            playable=CLOCK()
            subprocess.run(["ffmpeg","-v","error","-xerror","-i","pipe:0",
                            "-map","0:v:0","-f","null","-"], input=clip.content,
                           check=True,timeout=15,env=vision._env())
        finally:
            camera.join(45)
            client.post(f"/api/cameras/{cid}/stop").raise_for_status()

    if camera.is_alive() or len(sent)!=count:
        raise RuntimeError("Incomplete RTSP replay.")
    timing_error=max(abs(t-sent[0]-i/15) for i,t in enumerate(sent))
    if timing_error>.2:
        raise RuntimeError("RTSP replay exceeded the 200 ms pacing tolerance.")
    info=client.get(f"/api/events/{eid}").raise_for_status().json()
    matching=[d for d in decisions if d[1]==alert["kind"] and d[2]==info["offset"]]
    linked=[t for t,post in posts if post.get("url")==[f"https://review.invalid/#event={eid}"]]
    if not alert["live"] or info["camera_id"]!=cid or len(matching)!=1 or len(linked)!=1:
        raise RuntimeError("Alert, video, cue and phone request did not match uniquely.")
    decision, kind, offset=matching[0]
    if min(received, linked[0]) < decision:
        raise RuntimeError("Non-monotonic timestamps.")
    def ms(seconds):
        return round(seconds*1000,3)
    return dict(kind=kind, source_offset_s=offset, sent_frames=len(sent),
                max_pacing_error_ms=ms(timing_error),
                decision_from_rtsp_start_ms=ms(decision-sent[0]),
                sse_after_decision_ms=ms(received-decision),
                mock_push_after_decision_ms=ms(linked[0]-decision),
                full_clip_fetch_after_decision_ms=ms(playable-decision),
                decoded=True)


def trial(models,units,count):
    decisions,posts=[],[]
    original=Behavior.step
    def measured(self,raw,index):
        result=original(self,raw,index)
        if result is not None:
            decisions.append((CLOCK(),result["kind"],result["offset"]))
        return result
    def provider(request):
        posts.append((CLOCK(),parse_qs(request.content.decode())))
        return httpx.Response(200,json={"status":1})
    transport=httpx.MockTransport(provider)
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as http, \
            patch.dict(os.environ,{}), patch.object(Behavior,"step",measured):
        for key in tuple(os.environ):
            if key.startswith("AISLEWATCH_"):
                del os.environ[key]
        os.environ.update(AISLEWATCH_PHONE_ENABLED="1",AISLEWATCH_PUSHOVER_TOKEN="T"*30,
            AISLEWATCH_PUSHOVER_USER="U"*30,AISLEWATCH_OWNER_URL="https://review.invalid",
            AISLEWATCH_FLOW_MODELS=str(models))
        with patch("edge.workers.Phone",lambda db:Phone(db,transport=transport)):
            app=create_app(tmp)
        if app.state.workers.phone.transport is not transport:
            raise RuntimeError("Refusing to use a real phone network.")
        http.bind(("127.0.0.1",0))
        url=f"http://127.0.0.1:{http.getsockname()[1]}"
        server=uvicorn.Server(uvicorn.Config(app,log_level="error",access_log=False,
                              proxy_headers=False,ws="none",timeout_graceful_shutdown=4))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[http]},daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            if not server.started:
                raise RuntimeError("Could not start disposable HTTP service.")
            with httpx.Client(base_url=url,trust_env=False,timeout=65,
                              headers={"X-Aislewatch":"1","Origin":url}) as client:
                login=dict(name="Test owner",username="owner",store="Test",
                           password=secrets.token_urlsafe(20),demo=False)
                owner=client.post("/api/setup",json=login).raise_for_status().json()
                if owner["user"]["role"]!="owner":
                    raise RuntimeError("Invalid owner session.")
                return replay(client,app.state.storage,units,count,decisions,posts)
        finally:
            server.should_exit=True
            thread.join(20)
            if thread.is_alive():
                raise RuntimeError("Temporary server failed to stop.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--repeat",type=int,default=3)
    args=p.parse_args()
    if not 1<=args.repeat<=25:
        p.error("Choose 1 through 25 trials.")
    models=args.models.resolve(strict=True)
    setup_models.verify(models)
    source=(args.root/"actors/shoplifting/shoplifting-16.mp4").resolve(strict=True)
    with source.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    print(json.dumps(dict(clip=source.name,sha256=digest,zone=ZONE,mode="interaction")),flush=True)
    units,count=access_units(source)
    runs=[]
    for trial_number in range(1,args.repeat+1):
        result=trial(models,units,count)
        runs.append(result)
        print(json.dumps(dict(trial=trial_number,**result)),flush=True)
    print(json.dumps({"medians":{k:statistics.median(r[k] for r in runs)
                                 for k in runs[0] if k.endswith("_ms")}}),flush=True)


if __name__=="__main__":
    main()
