"""Retained comparison with prior clips and source-initialized diagnostics."""
import csv,sys,hashlib,json
from pathlib import Path
import numpy as np
import cv2 as cv
from .engine import Zone,replay,Engine
from .follow import iou
from concurrent.futures import ThreadPoolExecutor
from tools.pilot_regression import read,write,HIST,APP,KIT,digest
def legacy_area(name,wh,normal=True):
    w,h=wh
    s=min(320/w,180/h)
    x0=(320-w*s)/2;y0=(180-h*s)/2
    def box(r):
        x,y,a,b=r
        if normal:x,y,a,b=x*320,y*180,a*320,b*180
        return np.clip([(x-x0)/w/s,(y-y0)/h/s,(x+a-x0)/w/s,(y+b-y0)/h/s],0,1).tolist()
    return box
def windows(media,out):
    cv.setNumThreads(1)
    configs=json.loads((HIST/'zones.json').read_text())
    files={r['name']:r['sha256'] for r in read(HIST/'sources.csv')}
    groups=[r for r in read(KIT/'evidence/results.csv') if r['cohort']=='retail']
    known=dict((r['case'],r['pickups']) for r in read(APP/'pilot_evidence/candidate/windows.csv'))
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    def go(name):
        path=media/name
        if digest(path)!=files[name]:raise ValueError(name)
        config=configs[name]
        cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        try:
            v=legacy_area(name,(cap.get(3),cap.get(4)),False)
            zones=[Zone(k,'shelf',v(r)) for k,r in config['shelves'].items()]
            if config.get('basket'):zones.append(Zone('basket','basket',v(config['basket'])))
        finally:cap.release()
        rows=[]
        for r in groups:
            if r['file']!=name:continue
            record={k:r[k] for k in ('case','protocol','file','start','end','label')}
            key=r['case']
            try:
                data=replay(path,zones,start=float(r['start']),end=float(r['end']))
                (out/(key+'.json')).write_text(json.dumps(data))
                record.update(v15=known[key],v16=len(data['tracks']),resolved=sum(t['placement']['destination'] is not None for t in data['tracks']),error='')
            except ValueError as e:
                record.update(v15=known[key],v16='',resolved='',error=str(e))
            rows.append(record)
        print('done',name,flush=True)
        return rows
    with ThreadPoolExecutor(3) as pool:
        rows=sum(pool.map(go,sorted({r['file'] for r in groups})),[])
    write(out/'windows.csv',sorted(rows,key=lambda r:r['case']))
    for mode in ('selected','fixed'):
        s=[r for r in rows if r['protocol']==mode and r['label']!='uncertain' and r['v16']!='']
        print(mode,'tp fn fp tn',[sum((r['v16']>0)==b and r['label']==a for r in s) for a,b in [('yes',1),('yes',0),('no',1),('no',0)]])
def normalize(r,key):
    l,t,d,e=[float(r[key+'_'+a]) for a in ('x1','y1','x2','y2')]
    if 'scene' in r:
        l=(l-.21875)/.5625;d=(d-.21875)/.5625
    return l,t,d,e
def as_size(p):
    return p[0],p[1],p[2]-p[0],p[3]-p[1]
def assisted(r,path,zones,save):
    src=int(r['source_frame'])
    last=int(r['destination_frame'] or r['carry_frame'])
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    try:
        fps=cap.get(5)
        cap.set(cv.CAP_PROP_POS_FRAMES,src)
        detector=Engine(zones,seed=dict(seconds=src/fps,box=normalize(r,'source')))
        for i in range(src,last+1+round(.65*fps)):
            ok,im=cap.read()
            if not ok:
                if i<=last:raise ValueError('Missing labeled frame')
                break
            detector.step(i/fps,im)
            if not detector.active:break
        track=detector.result()['tracks'][0]
    finally:cap.release()
    save.write_text(json.dumps(track))
    def score(key):
        if not r[key+'_frame']:return ''
        frame=int(r[key+'_frame'])
        a=next((p[1:5] for p in track['points'] if round(p[0]*fps)==frame and p[1] is not None),None)
        if a is None:return 0.
        return round(iou(as_size(a),as_size(normalize(r,key))),5)
    return dict(case=r.get('case',r.get('scene')),source_frame=src,carry_iou=score('carry'),destination_iou=score('destination'),placement=track['placement']['kind'],reason=track['placement']['reason'])
def diagnostics(video,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    areas=json.loads((APP/'tools/retail-zones.json').read_text())
    labels=read(APP.parent/'Test-Results/Tracking-014/labels/retailaction_visibility.csv')
    def go(r):
        key=r['scene'];v=r['view']
        p=video/(key+'_'+v+'.mp4')
        convert=legacy_area(key,(600,600))
        zones=[Zone(k,'shelf',convert(b)) for k,b in areas[key][int(v)].items()]
        a=assisted(r,p,zones,out/('assisted'+key+'.json'))
        data=replay(p,zones)
        (out/('auto'+key+'.json')).write_text(json.dumps(data))
        hit=0
        for u in data['tracks']:
            scores=[max([iou(as_size(j[1:5]),as_size(normalize(r,stage))) for j in u['points'] if j[1] is not None and abs(j[0]-float(r[stage+'_s']))<=.1] or [0.]) for stage in ('source','carry')]
            hit+=int(min(scores)>=.20)
        return dict(**a,auto_paths=len(data['tracks']),auto_two_point=int(hit>0))
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(go,[r for r in labels if r['pickup']=='yes']))
    write(out/'anchors.csv',rows)
if __name__=='__main__':
    (windows if sys.argv[1]=='windows' else diagnostics)(Path(sys.argv[2]),Path(sys.argv[3]))
