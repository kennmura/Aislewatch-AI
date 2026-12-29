"""Frozen, retired research material only. No training or final-test mode."""
import sys,csv,time,json
from pathlib import Path
import cv2 as cv
from gr28.learn import read,save,sha
from .track import evaluate,scale
APP=Path(__file__).resolve().parents[1]
U=APP.parents[3]/'release/runs'
E=U/'eyes34'
D=U/'arms34'
MODEL=U/'gr28/fit3/model.json'
MODEL_SHA='384cdb72669ec20c6df5eaf500e4e490b05e8da1a47227c5fbaa84fd16c314d4'
MEDIA=U.parents[3]/'v16/freshA'
def need(ok):
    if not ok:raise ValueError('private input mismatch')
def model():
    need(sha(MODEL)==MODEL_SHA)
    return read(MODEL)['learned']
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def inventory():
    return {p.name:sha(p) for p in [E/'long.csv',E/'review.csv',D/'PLAN.md',MODEL,
        APP/'arms34/track.py',APP/'arms34/study.py',APP/'gr28/tracks.py',APP/'region32/detect.py',
        APP/'gr28/edges.py',APP/'gr28/learn.py']}
def source(k):
    collection=rows(APP/'aisle16/evaluation'/(k+'-items.csv'))
    labels={r['case']:r for r in collection}
    seq=rows(E/'long.csv')+rows(E/'review.csv')
    file=MEDIA/(k+'.mp4')
    need({r['sha256'] for r in collection}=={sha(file)})
    events={}
    for key in (['M1E02','M1E06'] if k=='merl1' else ['M10E01','M10E05','M10E07']):
        a,b=[int(labels[key][p+'_frame']) for p in ('source','carry')]
        f={}
        for q in seq:
            if q['case']!=key:continue
            t=int(q['frame'])
            box=tuple(int(q[z]) for z in ('x1','y1','x2','y2'))
            need(0<=box[0]<box[2]<=920 and 0<=box[1]<box[3]<=680 and t not in f and q['visibility'] in ('clear','partial'))
            f[t]=scale(box,920,680),t==a,q['visibility']
        need(sorted(f)==list(range(a,b+1)))
        events[key]=f
    return file,int(collection[0]['frames']),events
def decode(file,n):
    cap=cv.VideoCapture(str(file))
    try:
        need(cap.isOpened() and cap.get(5)==30 and cap.get(7)==n)
        for t in range(n):
            ok,frame=cap.read()
            need(ok and frame.shape==(680,920,3) and cap.get(1)==t+1)
            yield frame
        need(not cap.read()[0])
    finally:cap.release()
def show(by):
    for k,r in by.items():
        for a,d in r['arms'].items():
            for case,v in d['paths'].items():
                print(case,a,*(v[x] for x in ('n','source','covered','best','first_break','endpoints')),d['scored'][case]['best'])
def execute(detector=None):
    cv.setNumThreads(1)
    f=model()
    by={}
    for k in ('merl1','merl10'):
        file,n,events=source(k)
        start=time.perf_counter()
        arms=evaluate(decode(file,n),events,f,*([detector] if detector else []))
        print(k,round(time.perf_counter()-start,2),flush=True)
        by[k]=dict(sha256=sha(file),n=n,arms=arms)
    show(by)
    return dict(clips=by,hashes=inventory(),review='AI estimates',human=False,training=False,qualification=False)
def verify(obj):
    need(obj['hashes']==inventory() and obj['human'] is obj['training'] is obj['qualification'] is False)
    for k,r in obj['clips'].items():
        file,n,events=source(k)
        need(r['n']==n and r['sha256']==sha(file) and set(r['arms'])==set('ABC'))
        for a,d in r['arms'].items():
            need(d['supplied']=={'A':0,'B':len(events),'C':sum(map(len,events.values()))}[a])
            for key,f in events.items():
                z=d['paths'][key]
                need(z['n']==len(f) and z['best']<=z['covered']<=len(f))
                if a=='C':need(z['covered']==len(f))
    need(set(obj['clips'])=={'merl1','merl10'})
if __name__=='__main__':
    target=D/'results.json'
    if sys.argv[1:]==['--record']:
        obj=execute()
        verify(obj)
        save(target,obj)
    elif sys.argv[1:]==['--verify']:
        obj=read(target)
        verify(obj)
        show(obj['clips'])
    elif sys.argv[1:]==['--repeat']:
        need(execute()==read(target))
    else:raise SystemExit(2)
