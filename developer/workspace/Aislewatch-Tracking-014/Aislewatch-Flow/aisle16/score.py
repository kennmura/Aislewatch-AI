"""Held-apart camera diagnostic. No optimization or source material supplied to training."""
from pathlib import Path
import csv,sys,json,hashlib,time,platform
import cv2 as cv
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from .baseline import inputs,ROOT
from .engine import replay,Zone
from .follow import iou
from .history import as_size,normalize,assisted
from tools.pilot_regression import read,write,digest
from tools.pilot_score import binary
NAMES=['merl1','merl10']
def frozen():
    here=ROOT.parent
    parts=sorted([*here.glob('*.py'),*ROOT.glob('*.*'),*(here/'models').glob('*')])
    return dict(protocol='single overhead camera, report once for engineering only',
                horizon=[.5,130,125],sample_hz=10,assisted_hz=30,assisted_iou=.30,
                anchor_tolerance=.1,action='first pickup timestamp within a five-second window',
                files={p.relative_to(here).as_posix():digest(p) for p in parts if p.is_file()},
                environment=[cv.__version__,np.__version__,platform.python_version()])
def auto(media,out):
    cv.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    receipt=frozen()
    (out/'freeze.json').write_text(json.dumps(receipt,indent=2))
    def go(name):
        p,z=inputs(media,name)
        zones=[Zone(**a) for a in z]
        r=replay(p,zones,start=.5,end=130 if name=='merl1' else 125,overhead=True)
        (out/(name+'.json')).write_text(json.dumps(r))
    with ThreadPoolExecutor(2) as pool:list(pool.map(go,NAMES))
    if receipt!=frozen():raise ValueError('Components changed after freeze')
def guided(media,out):
    cv.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    receipt=frozen()
    (out/'freeze.json').write_text(json.dumps(receipt,indent=2))
    def go(r):
        name=Path(r['file']).stem
        p,z=inputs(media,name)
        return assisted(r,p,[Zone(**a) for a in z],out/(r['case']+'.json'))
    labels=sum([read(ROOT/(a+'-items.csv')) for a in NAMES],[])
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(go,labels))
    if receipt!=frozen():raise ValueError('Components changed after freeze')
    write(out/'guided.csv',rows)
def match(points,box,seconds,tol=.1):
    return max([iou(as_size(p[1:5]),as_size(box)) for p in points if p[1] is not None and abs(p[0]-seconds)<=tol+1e-7] or [0.])
def metrics(rows,name):
    return binary(*[sum((z['label']==y and bool(int(z[name]))==v) for z in rows) for y,v in [('yes',1),('yes',0),('no',1),('no',0)]])
def score(prior,auto_path,guided_path,out):
    out.mkdir(parents=True,exist_ok=False)
    for root in (auto_path,guided_path):
        if json.loads((root/'freeze.json').read_text())!=frozen():raise ValueError('Frozen inputs differ')
    rows=[]
    details=[]
    traces=[]
    refs={r['case']:r for r in read(guided_path/'guided.csv')}
    for name in NAMES:
        filename=name+'.json'
        old=json.loads((prior/filename).read_text())
        now=json.loads((auto_path/filename).read_text())
        oldtimes=[e['seconds'] for e in old['events'] if e['kind']=='pickup']
        newtimes=[e['pickup']['seconds'] for e in now['tracks']]
        windows=read(ROOT/(name+('-fixed.csv' if name=='merl1' else '-windows.csv')))
        assert len(windows)==(26 if name=='merl1' else 25)
        for i,r in enumerate(windows):
            a,b=float(r['start']),float(r['end'])
            assert (a,b)==(i*5,i*5+5)
            rec={k:r[k] for k in ('case','file','start','end','label')}
            for key,times in [('v15',oldtimes),('v16',newtimes)]:
                value=sum(a<=t<b for t in times)
                rec[key]=value
                rec[key+'_result']='excluded' if r['label']=='uncertain' else (('TP' if value else 'FN') if r['label']=='yes' else ('FP' if value else 'TN'))
            rec['note']=r['note']
            rows.append(rec)
        matched=set()
        for r in read(ROOT/(name+'-items.csv')):
            candidates=[]
            for tr in now['tracks']:
                if tr['item_id'] in matched:continue
                hit=min(match(tr['points'],normalize(r,k),float(r[k+'_frame'])/30) for k in ('source','carry'))
                candidates.append((hit,tr['item_id'],tr))
            best,tid,tr=max(candidates,default=(0.,None,None))
            linked=best>=.30
            if linked:matched.add(tid)
            resolved=False
            if linked and r['visibility']=='visible_return':
                e=tr['placement']
                resolved=(e['kind']=='shelf' and float(r['release_earliest_frame'])/30-.2<=e['seconds']<=float(r['release_latest_frame'])/30+.2 and
                          match(tr['points'],normalize(r,'destination'),float(r['destination_frame'])/30)>=.30)
            v=refs[r['case']]
            details.append(dict(case=r['case'],file=r['file'],visibility=r['visibility'],source=r['source_s'],carry=r['carry_s'],
                destination=r['destination_s'],auto_min_iou=round(best,5),auto_linked=int(linked),
                auto_correct_return=int(resolved) if r['visibility']=='visible_return' else '',
                assisted_carry_iou=v['carry_iou'],assisted_destination_iou=v['destination_iou'],assisted_placement=v['placement']))
        for r in read(ROOT/(name+'-trace.csv')):
            if r['phase']=='source' or not r['x1'] or r['visibility']=='hidden':continue
            tr=json.loads((guided_path/(r['case']+'.json')).read_text())
            t=float(r['frame'])/30
            if t<=tr['points'][0][0]+1e-7:continue
            box=tuple(float(r[k]) for k in ('x1','y1','x2','y2'))
            traces.append(dict(case=r['case'],frame=r['frame'],assisted_iou=round(match(tr['points'],box,t,.001),5)))
    summary={c:metrics(rows,c) for c in ('v15','v16')}
    summary.update(files={n:{c:metrics([r for r in rows if r['file']==n+'.mp4'],c) for c in ('v15','v16')} for n in NAMES},
        auto_links=sum(r['auto_linked'] for r in details),cases=len(details),
        auto_returns=sum(int(r['auto_correct_return'] or 0) for r in details),
        assisted_carries=sum(float(r['assisted_carry_iou'])>=.30 for r in details),
        visible_releases=sum(r['visibility']=='visible_return' for r in details),
        trace_hits=sum(r['assisted_iou']>=.30 for r in traces),trace_count=len(traces),
        release=False,staff_false_alarms=None)
    for n,data in [('windows',rows),('items',details),('trace',traces)]:write(out/(n+'.csv'),data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=='__main__':
    {'auto':auto,'guided':guided,'score':score}[sys.argv[1]](*map(Path,sys.argv[2:]))
