"""Integration gate with external, non-generated recordings. No outside connections."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from edge.app import create_app
from edge.db import uid,stamp
from edge.phone import Phone

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from test_vision_rtsp import serve


def decode(content):
    sp.run(['ffmpeg','-v','error','-xerror','-i','pipe:0','-map','0:v:0','-f','null','-'],
           input=content,check=True,timeout=30)


def until(probe,timeout=65):
    start=time.monotonic()
    while time.monotonic()-start < timeout:
        current=probe()
        if current: return current
        time.sleep(.2)
    raise RuntimeError("Timed out waiting for camera or alert")


def run(root,models):
    token=secrets.token_urlsafe(40)
    posts=[]
    def receiver(req):
        posts.append(parse_qs(req.content.decode()))
        return httpx.Response(200,json={'status':1})
    fake=httpx.MockTransport(receiver)
    url="http://127.0.0.1:8765"
    private="https://review.invalid"
    for k in list(os.environ):
        if k.startswith("AISLEWATCH_"):
            del os.environ[k]
    os.environ.update(AISLEWATCH_PHONE_ENABLED="1",AISLEWATCH_PUSHOVER_TOKEN="X"*30,
       AISLEWATCH_PUSHOVER_USER="Y"*30,AISLEWATCH_OWNER_URL=private,
       AISLEWATCH_FLOW_MODELS=str(models.resolve()),AISLEWATCH_POS_TOKEN=token)
    with tempfile.TemporaryDirectory() as home:
        with patch('edge.workers.Phone',lambda storage:Phone(storage,transport=fake)):
            app=create_app(home)
        store=app.state.storage
        assert app.state.workers.phone.transport is fake
        with TestClient(app,base_url=url,headers={"Origin":url,"X-Aislewatch":"1"}) as client:
            login=dict(username='tester',password=secrets.token_urlsafe(20))
            client.post('/api/setup',json=dict(**login,name="Test owner",store="Temporary")).raise_for_status()
            def state():return client.get('/api/state').raise_for_status().json()
            def view(key):return client.get(f'/api/events/{key}/journey').raise_for_status().json()
            def step(key,action,**fields):
                return client.post(f'/api/events/{key}/journey',
                    json=dict(action=action,revision=view(key)["revision"],**fields)).raise_for_status().json()
            def upload(file,zone):
                with file.open('rb') as f:
                    reply=client.post('/api/upload',data=dict(name=file.stem,analysis='interaction',
                        zone=json.dumps(zone)),files={'file':(file.name,f,'video/mp4')}).raise_for_status()
                cid=reply.json()["id"]
                def finished():
                    camera=next(c for c in state()['cameras'] if c["id"]==cid)
                    assert camera["status"]!="error"
                    return camera["status"]=="complete"
                until(finished)
                return [e for e in state()["events"] if e["camera_id"]==cid]
            # Paired scenes selected for UI integration. Aggregate results include every failure.
            for scene in ("000103","000150"):
                source=root/'test'/scene
                data=json.loads((source/'metadata.json').read_text())["content"]["action_cam"]
                a,c=[data[rank]["frame_timestamps"] for rank in ("rank0","rank1")]
                assert a and a==c
                first,second=[upload(source/(rank+'_video.mp4'),[0,0,1,1])[0] for rank in ("rank0","rank1")]
                delta=first["clip_start"]-second["clip_start"]
                info=step(first["id"],'link',other_id=second['id'],sync_seconds=delta)
                assert info["links"][0]["event_id"]==second["id"]
                for event in (first,second):
                    video=client.get('/api/events/'+event['id']+'/clip').raise_for_status()
                    decode(video.content)
                print("Linked, fetched and decoded",scene,first["kind"],second["kind"],flush=True)
            assert not posts
            # Replay a recorded, staged scene via loopback RTSP. H.264 encoding is transport only.
            source=root/'actors'/'shoplifting'/'shoplifting-16.mp4'
            encoded=sp.check_output(["ffmpeg","-v","error","-i",str(source),"-an","-r","15",
               "-c:v","libx264","-threads","1","-crf","13","-preset","ultrafast",
               "-x264-params","bframes=0:keyint=15:aud=1:slice-max-size=20000","-f","h264","pipe:1"])
            nals=[u for u in re.split(b"\x00\x00\x00?\x01",encoded) if u]
            with socket.socket() as listener:
                listener.bind(("127.0.0.1",0))
                listener.settimeout(30)
                listener.listen(1)
                key=uid()
                with store.open(True) as db:
                    uri="rtsp://127.0.0.1:"+str(listener.getsockname()[1])+"/real"
                    db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,live,enabled,
                       status,created_at,updated_at,analysis) VALUES(?, 'Staged', '',?, ?,50,1,0,
                       'paused',?,?,'interaction')""",(key,store.cipher.encrypt(uri.encode()),
                       '[0.535,0.34,0.24,0.56]',stamp(),stamp()))
                times=[]
                def pace(n):
                    if not times: times.append(time.monotonic())
                    time.sleep(max(0,times[0]+n/15-time.monotonic()))
                t=threading.Thread(target=serve,args=(listener,nals,pace),daemon=True)
                t.start()
                client.post('/api/cameras/'+key+'/start').raise_for_status()
                t.join(50)
                assert not t.is_alive()
                until(lambda: next(c for c in state()['cameras'] if c['id']==key)['status']=='reconnecting',40)
                client.post('/api/cameras/'+key+'/stop').raise_for_status()
            events=[e for e in state()['events'] if e['camera_id']==key]
            print('Live replay',source.name,[(e['kind'],e['evidence'],e['duration']) for e in events],flush=True)
            urgent=next(e for e in events if e["urgency"]=="immediate")
            eid=urgent['id']
            assert view(eid)['has_item'] is False
            assert any(post['url']==[private+"/#event="+eid] for post in posts)
            # Subsequent actions are TEST STAFF INPUTS, never inferred payment or exit labels.
            assert 'exit' not in view(eid)['actions']
            step(eid,'removed')
            step(eid,'bind',sku='A10',item_ref='SKU-UNIT-01')
            step(eid,'basket')
            step(eid,'checkout')
            step(eid,'unclear')
            assert step(eid,'exit')['priority']=='high'
            until(lambda:any('High priority' in p['message'][0] and
                  p['url']==[private+"/#event="+eid] for p in posts))
            pos=TestClient(app,base_url=url,headers={"X-Aislewatch":"1","Authorization":"Bearer "+token})
            try:
                line=dict(sku="A10",item_ref="SKU-UNIT-01",line_id="sale1:1",action="paid")
                assert pos.post('/api/pos',json={**line,'sku':'other'}).status_code==404
                assert pos.post('/api/pos',json=line).json()['stage']=='closed'
                assert pos.post('/api/pos',json=line).json()['replayed']
                assert pos.post('/api/pos',json={**line,'action':'void'}).json()['stage']=='exit_review'
            finally:
                pos.close()
            print('Simulated owner push, staff steps, exit, wrong SKU, sale, duplicate and void passed',flush=True)
            phone=TestClient(app,base_url=private,client=('127.0.0.1',54321),
                 headers={"Origin":private,"X-Forwarded-Proto":"https","X-Aislewatch":"1"})
            try:
                assert phone.get('/viewer/events/'+eid+'/clip').status_code==401
                phone.post('/viewer/login',json=login).raise_for_status()
                assert phone.get('/viewer/events/'+first['id']).json()["views"][0]["id"]==second['id']
                mobile=phone.get('/viewer/events/'+eid+'/clip').raise_for_status()
                desktop=client.get('/api/events/'+eid+'/clip').raise_for_status()
                assert mobile.content==desktop.content
                decode(mobile.content)
                print('Matching mobile and desktop footage, linked angles and guest denial passed',flush=True)
            finally:
                phone.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path,required=True)
    args=p.parse_args()
    with patch.dict(os.environ,{}):
        run(args.root,args.models)
