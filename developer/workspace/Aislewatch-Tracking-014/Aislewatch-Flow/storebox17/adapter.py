"""Explicit owner-selected video inputs. Never discover or change devices."""
from base64 import b64encode
import ipaddress
import platform
import re
import threading
import time
from urllib.parse import quote, unquote, urlsplit

SLOT=threading.BoundedSemaphore(1)
PRIVATE=tuple(ipaddress.IPv4Network(n) for n in ('192.168.0.0/16','172.16.0.0/12','10.0.0.0/8'))
def check(v,msg='Check the selected camera settings.'):
    if not v:raise ValueError(msg)
def host(v):
    try:
        ip=ipaddress.IPv4Address(v)
        if isinstance(v,str) and str(ip)==v and any(ip in n for n in PRIVATE):return v
    except (ValueError,TypeError):pass
    raise ValueError('Use the private numeric IPv4 address of an authorized LAN device.')
def integer(v,maximum):
    check(type(v) is int and 1<=v<=maximum,'Check the port and channel numbers.')
    return v
def safe_url(u):
    try:
        check(isinstance(u,str) and 0<len(u)<=2048 and u.startswith("rtsp://"))
        check(all(32<ord(c)<127 and c not in ("'",'"',"\\","#") for c in u))
        check(not re.search(r'%(?![a-fA-F0-9]{2})|%(?:0[0-9A-Fa-f]|1[0-9A-Fa-f]|7[Ff])',u))
        p=urlsplit(u)
        check(p.netloc.count('@')<=1 and not p.netloc.endswith(':'))
        host(p.hostname)
        if p.port is not None:integer(p.port,65535)
        return u
    except (ValueError,TypeError,AttributeError):
        raise ValueError("Check the private RTSP address, valid port and URL encoding.") from None
def account(d):
    name,pwd=d.get("username",""),d.get("password","")
    check(all(isinstance(s,str) and len(s)<=256 and all(ord(c)>=32 for c in s) for s in (name,pwd)))
    check(name or not pwd,"Enter a read-only username.")
    check(':' not in name)
    return (quote(name,safe='')+':'+quote(pwd,safe='')+'@') if name else ''
def usb_input(uri):
    check(isinstance(uri,str) and uri.startswith('usb:'))
    device=unquote(uri[4:])
    check('usb:'+quote(device,safe='')==uri)
    if platform.system()=='Windows':
        check(re.fullmatch(r"[\w ().,+#&-]{1,128}",device) and device.strip(),
              'Enter the exact DirectShow video name. No audio or device paths.')
        return ['-f','dshow','-i','video='+device]
    check(platform.system()=='Linux' and re.fullmatch(r'/dev/video[0-9]{1,3}',device),
          'Select a Linux /dev/videoN camera or a Windows DirectShow camera.')
    return ['-f','v4l2','-i',device]
def resolve(d):
    check(type(d) is dict)
    kind=d.get("kind")
    if kind=='url':return safe_url(d.get('url'))
    if kind=='usb':
        check(isinstance(d.get('device'),str))
        u='usb:'+quote(d['device'],safe='')
        usb_input(u)
        return u
    h=host(d.get('host'))
    port=integer(d.get('port',554),65535)
    ch=integer(d.get('channel',1),256)
    stream=d.get('stream','sub')
    check(stream in ('main','sub'))
    auth=account(d)
    sub=int(stream=='sub')
    if kind=='onvif':
        from .onvif import selected
        return selected(d,auth)
    if kind=='custom':path=d.get('path')
    elif kind=='hikvision':path=f'/Streaming/channels/{ch}0{sub+1}'
    elif kind=='dahua':path=f'/cam/realmonitor?channel={ch}&subtype={sub}'
    elif kind=='reolink':path=f'/Preview_{ch:02d}_{stream}'
    elif kind=='axis':path=f'/axis-media/media.amp?camera={ch}&audio=0'
    else:raise ValueError('Choose an available camera type.')
    check(isinstance(path,str) and path.startswith('/') and not path.startswith('//'),'Enter a stream path beginning with /')
    return safe_url(f'rtsp://{auth}{h}:{port}{path}')
def read_sample(source):
    from edge import vision
    stop=threading.Event()
    begin=time.monotonic()
    timer=threading.Timer(14,stop.set)
    timer.daemon=True
    stream=vision._frames(source,True,stop)
    timer.start()
    try:
        raw=None
        for _ in range(3):
            raw=next(stream)
        return dict(preview=b64encode(vision._jpeg(raw)).decode('ascii'),
                    sample_ms=round(1000*(time.monotonic()-begin)),frames=3,
                    width=vision.W,height=vision.H,analysis_fps=vision.FPS)
    finally:
        timer.cancel()
        stop.set()
        stream.close()
def probe(d):
    check(SLOT.acquire(False),'Another test is running. Wait for it to finish.')
    try:
        src=resolve(d)
        try:return read_sample(src)
        except Exception:
            raise ValueError('No usable frames. Check video access, channel, codec and driver. Try the H.264 substream.') from None
    finally:SLOT.release()
