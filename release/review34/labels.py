"""Validate human review before exposing anonymous boxes to the detector."""
import re,json
from hashlib import sha256
from pathlib import Path
import cv2 as cv
from release.intake.gate import require,verify_asset,Blocked,read_small
from release.intake.media import check_container

def digest(raw):return sha256(raw).hexdigest()
def unique(pairs):
    require(len(pairs)==len(dict(pairs)),'duplicate_key')
    return dict(pairs)
def parse(raw):
    return json.loads(raw,object_pairs_hook=unique,
       parse_constant=lambda c: (_ for _ in ()).throw(Blocked('nonfinite')))
def exact(x,keys):
    require(type(x) is dict and set(x)==set(keys.split()),'unexpected_schema')
def token(x):
    return type(x) is str and bool(re.fullmatch('[0-9a-f]{16}',x)) and int(x,16)!=0
def checksum(x):
    return type(x) is str and bool(re.fullmatch('[0-9a-f]{64}',x)) and int(x,16)!=0
def validate(d,source,role):
    exact(d,'schema video tracks training_consent')
    require(d['schema']=='aislewatch.mark34.v1' and role in ('train','val'),'invalid_role')
    require(d['training_consent'] is (role=='train'),'explicit_role_consent')
    v=d['video']
    exact(v,'sha256 bytes width height fps_num fps_den frames timing_verified')
    require(checksum(source) and v['sha256']==source and v['timing_verified'] is True,'timing_or_digest')
    for k,limit in [('width',4096),('height',4096),('bytes',256*1024**2),('frames',18000),('fps_num',10**6),('fps_den',10**6)]:
        require(type(v[k]) is int and 0<v[k]<=limit,'invalid_dimensions')
    require(1<=v['fps_num']/v['fps_den']<=60,'unsupported_fps')
    require(type(d['tracks']) is list and 0<len(d['tracks'])<=100,'empty_tracks')
    ids=set(); seen=set(); events=0; count=0
    for tr in d['tracks']:
        exact(tr,'id marks reviewed')
        k=tr['id']
        require(type(k) is str and re.fullmatch('[A-Za-z0-9_-]{1,32}',k) and k not in ids and tr['reviewed'] is True,'review_required')
        ids.add(k)
        marks=tr['marks']
        require(type(marks) is list and marks and len(marks)+count<=100000,'invalid_length')
        count+=len(marks)
        start=end=None; last=None; visible=0
        for m in marks:
            exact(m,'frame box visibility event')
            t=m['frame']; b=m['box']; status=m['visibility']; event=m['event']
            require(type(t) is int and 0<=t<v['frames'] and (last is None or t==last+1),'gap_or_duplicate')
            last=t
            if status in ('clear','partial'):
                require(type(b) is list and len(b)==4 and all(type(i) is int for i in b) and
                    0<=b[0]<b[2]<=v['width'] and 0<=b[1]<b[3]<=v['height'],'invalid_box')
                require((t,*b) not in seen,'duplicate_physical_box')
                seen.add((t,*b));visible+=1
            else:require(status in ('hidden','uncertain') and b is None and event in ('none','unresolved'),'invalid_gap')
            if event=='pickup':
                require(start is None,'repeated_pickup')
                start=t
            elif event!='none':
                require(start is not None and end is None and event in ('same_shelf','different_shelf','basket','cart','other','unresolved'),'invalid_release')
                end=t;events+=1
        require(visible and (start is None)==(end is None),'incomplete_review')
    require(events>0,'missing_journey')
    return d

def pixels(file,v):
    require(file.stat().st_size==v['bytes'],'video_size_changed')
    verify_asset(file,v['sha256'])
    check_container(file)
    cap=cv.VideoCapture(str(file),cv.CAP_FFMPEG)
    try:
        fps=v['fps_num']/v['fps_den']
        require(cap.isOpened() and abs(cap.get(cv.CAP_PROP_FPS)-fps)<1e-4 and
                cap.get(cv.CAP_PROP_FRAME_COUNT)==v['frames'],'video_changed')
        for t in range(v['frames']):
            ok,frame=cap.read()
            require(ok and frame.shape==(v['height'],v['width'],3) and cap.get(cv.CAP_PROP_POS_FRAMES)==t+1 and
                    abs(cap.get(cv.CAP_PROP_POS_MSEC)-1000*t/fps)<1.5,'variable_or_unverified_timing')
            yield frame
        require(not cap.read()[0],'unlisted_frames')
    finally:cap.release()
    verify_asset(file,v['sha256'])

def evaluate_review(d,frames):
    """Only the scorer and the two intervention builders receive labels."""
    from arms34.track import scale,Tracker,anonymous,detect,features,measure,extractor
    from arms34.study import model
    from collections import defaultdict
    v=d['video']; interventions={k:defaultdict(set) for k in 'ABC'}
    events={}
    for tr in d['tracks']:
        active=False
        for mark in tr['marks']:
            t=mark['frame']; event=mark['event']; box=mark['box']
            if event=='pickup':active=True
            if box:
                box=scale(box,v['width'],v['height'])
                if event=='pickup':interventions['B'][t].add(box)
                interventions['C'][t].add(box)
            if active:
                events.setdefault(tr['id'],{})[t]=(box,event=='pickup',mark['visibility'])
                if event not in ('pickup','none'):active=False
    wanted={t for f in events.values() for t in f}
    engine=extractor(); weights=model()
    branches={a:Tracker(weights) for a in 'ABC'}
    matches={a:{} for a in branches}
    for t,frame in enumerate(frames):
        lab,raw=detect(engine,frame)
        for a,tr in branches.items():
            out=tr.step(t,[features(lab,b) for b in anonymous(raw,interventions[a].get(t,()))])
            if t in wanted:matches[a][t]=out
    require(t+1==v['frames'],'short_decode')
    result={}
    for a,tr in branches.items():
        tr.finish()
        result[a]=dict(measure(events,matches[a],tr.approved),ntracks=tr.next,above=len(tr.approved),
            supplied=sum(map(len,interventions[a].values())))
    return result
