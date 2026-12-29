"""Read-only ONVIF Media1 lookup on one explicitly authorized IPv4 device.

No subnet discovery, proxy, device write, redirect or third-party endpoint.
Use HTTPS with a trusted device certificate or an isolated camera VLAN.
"""
import base64
import datetime
import hashlib
import http.client
import os
import re
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from .adapter import host,integer,safe_url,check,account

DEVICE='http://www.onvif.org/ver10/device/wsdl'
MEDIA='http://www.onvif.org/ver10/media/wsdl'
SEC='http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-'
LIMIT=512*1024
def restrict(url,ip,tls):
    check(isinstance(url,str) and len(url)<=2048 and all(32<ord(c)<127 for c in url))
    p=urlsplit(url)
    check(p.scheme==('https' if tls else 'http') and p.hostname==ip and
          p.username is None and not p.fragment and not p.query and
          re.fullmatch(r'/[a-zA-Z0-9_.\-/]+',p.path) and '..' not in p.path and '//' not in p.path)
    if p.port is not None:integer(p.port,65535)
    return p
def header(d):
    if not d.get('username'):return ''
    nonce=os.urandom(20)
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    # Standard UsernameToken PasswordDigest format as specified by WS-Security.
    digest=hashlib.sha1(nonce+now.encode()+d.get('password','').encode()).digest()
    enc=lambda s:base64.b64encode(s).decode('ascii')
    return (f'<s:Header><w:Security xmlns:w="{SEC}wssecurity-secext-1.0.xsd" '
            f'xmlns:u="{SEC}wssecurity-utility-1.0.xsd"><w:UsernameToken>'
            f'<w:Username>{escape(d["username"])}</w:Username>'
            f'<w:Password Type="{SEC}username-token-profile-1.0#PasswordDigest">{enc(digest)}</w:Password>'
            f'<w:Nonce EncodingType="{SEC}soap-message-security-1.0#Base64Binary">{enc(nonce)}</w:Nonce>'
            f'<u:Created>{now}</u:Created></w:UsernameToken></w:Security></s:Header>')
def post(p,body,action,deadline):
    factory=http.client.HTTPSConnection if p.scheme=="https" else http.client.HTTPConnection
    remaining=lambda:max(.05,min(3,deadline-time.monotonic()))
    conn=factory(p.hostname,p.port,timeout=remaining())
    try:
        conn.request('POST',p.path,body,{'Content-Type':'application/soap+xml; charset=utf-8; action="'+action+'"','Connection':'close'})
        response=conn.getresponse()
        check(response.status==200)
        raw=bytearray()
        while True:
            check(len(raw)<=LIMIT and time.monotonic()<deadline)
            piece=response.read1(16384)
            if not piece:break
            raw.extend(piece)
        return bytes(raw)
    finally:conn.close()
def ask(d,url,ns,command,fields,deadline):
    p=restrict(url,host(d['host']),d.get('tls',False))
    check(time.monotonic()<deadline)
    envelope=(f'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:m="{ns}" '
        f'xmlns:t="http://www.onvif.org/ver10/schema">{header(d)}<s:Body>'
        f'<m:{command}>{fields}</m:{command}></s:Body></s:Envelope>')
    raw=post(p,envelope.encode('utf-8'),ns+'/'+command,deadline)
    check(0<len(raw)<=LIMIT and b'<!' not in raw and b'\0' not in raw)
    root=ET.fromstring(raw.decode('utf-8'))
    result=root.find('./{*}Body/{*}'+command+'Response')
    check(result is not None)
    return result
def media_endpoint(d,deadline):
    account(d)
    ip=host(d.get('host'))
    tls=d.get('tls',False)
    check(type(tls) is bool)
    port=integer(d.get("service_port",443 if tls else 80),65535)
    device=f'{"https" if tls else "http"}://{ip}:{port}/onvif/device_service'
    response=ask(d,device,DEVICE,'GetCapabilities','<m:Category>Media</m:Category>',deadline)
    url=response.findtext('./{*}Capabilities/{*}Media/{*}XAddr')
    restrict(url,ip,tls)
    return url
def profiles(d):
    try:
        deadline=time.monotonic()+10
        url=media_endpoint(d,deadline)
        root=ask(d,url,MEDIA,'GetProfiles','',deadline)
        choices=[]
        for node in root.findall('./{*}Profiles')[:64]:
            token=node.get('token','')
            check(re.fullmatch(r'[\w.:-]{1,128}',token))
            info=node.find('./{*}VideoEncoderConfiguration')
            if info is None:continue
            codec=info.findtext('./{*}Encoding','')
            w=info.findtext('./{*}Resolution/{*}Width','')
            h=info.findtext('./{*}Resolution/{*}Height','')
            name=node.findtext('./{*}Name','')[:64]
            label=' '.join((name,codec,w+'×'+h))[:96]
            choices.append({'token':token,'label':label})
        check(choices)
        return choices
    except Exception:
        raise ValueError('No usable ONVIF Media1 profiles. Check the service port, clock, certificate and read-only account, or enter RTSP manually.') from None
def selected(d,auth):
    try:
        deadline=time.monotonic()+10
        token=d.get('profile')
        check(re.fullmatch(r'[\w.:-]{1,128}',token))
        url=media_endpoint(d,deadline)
        reply=ask(d,url,MEDIA,'GetStreamUri',
          '<m:StreamSetup><t:Stream>RTP-Unicast</t:Stream><t:Transport><t:Protocol>RTSP</t:Protocol></t:Transport></m:StreamSetup>'
          f'<m:ProfileToken>{escape(token)}</m:ProfileToken>',deadline)
        stream=reply.find('./{*}MediaUri')
        check(stream is not None)
        for name in ("InvalidAfterConnect","InvalidAfterReboot"):
            check(stream.findtext('./{*}'+name,'').lower() in ('false','0'))
        check(stream.findtext('./{*}Timeout','') in ('PT0S','PT0.0S','PT00H00M00S'))
        u=urlsplit(safe_url(stream.findtext('./{*}Uri')))
        check(u.hostname==d["host"] and u.username is None)
        return safe_url(u._replace(netloc=auth+u.netloc).geturl())
    except Exception:
        raise ValueError('No reusable same-camera RTSP stream. Check the selected ONVIF profile or use manual RTSP.') from None
