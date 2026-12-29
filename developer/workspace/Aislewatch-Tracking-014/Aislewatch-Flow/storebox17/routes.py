"""Mount inside the existing local authenticated edge process."""
from collections import OrderedDict
import json
import secrets
import threading
import time

from . import adapter, onvif

class Tickets:
    def __init__(self,storage):
        self.storage=storage
        self.lock=threading.Lock()
        self.tickets=OrderedDict()
    def new(self,owner,source):
        with self.lock:
            while len(self.tickets)>=16:self.tickets.popitem(last=False)
            key=secrets.token_urlsafe(32)
            self.tickets[key]=(owner,time.monotonic()+180,self.storage.cipher.encrypt(source.encode()))
            return key
    def consume(self,owner,key):
        with self.lock:
            if type(key) is str and key in self.tickets:
                uid,expiry,payload=self.tickets[key]
                if uid==owner:
                    self.tickets.pop(key)
                    if time.monotonic()<expiry:return self.storage.cipher.decrypt(payload).decode()
        raise ValueError('Test the video again before saving.')
def mount(api,owner,storage,workers,capacity,rights,public):
    from fastapi import Depends, HTTPException
    from edge.db import stamp,uid,audit
    tickets=Tickets(storage)
    def budget():
        with storage.open() as db:capacity(db,rights())
    @api.post('/api/setup/video/profiles')
    def list_profiles(data:dict,user=Depends(owner)):
        budget()
        if not adapter.SLOT.acquire(False):raise HTTPException(409,'Wait for the previous camera check.')
        try:return {'profiles':onvif.profiles(data)}
        except ValueError as e:raise HTTPException(422,str(e)) from None
        finally:adapter.SLOT.release()
    @api.post('/api/setup/video/test')
    def check_video(data:dict,user=Depends(owner)):
        budget()
        if not adapter.SLOT.acquire(False):raise HTTPException(409,'Wait for the previous camera check.')
        try:
            source=adapter.resolve(data)
            result=adapter.read_sample(source)
            return dict(result,ticket=tickets.new(user['id'],source))
        except Exception:
            raise HTTPException(422,'No usable video. Verify the address, read-only login, channel, driver and codec. Try the H.264 substream.') from None
        finally:adapter.SLOT.release()
    @api.post('/api/setup/video/save')
    def save_video(data:dict,user=Depends(owner)):
        from edge.app import NewCamera
        try:
            info=NewCamera(name=data.get('name'),location=data.get('location',''),url='pending',
                           zone=data.get('zone',[0,0,1,1]),
                           focus=data.get('focus','all'),sensitivity=data.get('sensitivity',50))
            if len(info.zone)!=4:raise ValueError('One watch area required.')
            source=tickets.consume(user['id'],data.get('ticket'))
        except (TypeError,ValueError):
            raise HTTPException(422,'Check the camera name and settings. A successful video test is valid once for three minutes.') from None
        key,now=uid(),stamp()
        with workers.lock,storage.open(True) as db:
            capacity(db,rights())
            for row in db.execute('SELECT uri FROM cameras WHERE live=1 AND uri IS NOT NULL'):
                if storage.cipher.decrypt(row['uri']).decode()==source:
                    raise HTTPException(409,'This input has already been added.')
            db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,focus,live,enabled,status,created_at,updated_at,analysis)
                         VALUES(?,?,?,?,?,?,?,1,0,'paused',?,?,'standard')""",
                       (key,info.name,info.location,storage.cipher.encrypt(source.encode()),json.dumps(info.zone),
                        info.sensitivity,info.focus,now,now))
            audit(db,user['username'],'Saved paused camera',key)
            return public(db.execute('SELECT * FROM cameras WHERE id=?',(key,)).fetchone())
