"""Compatibility only. Existing windows were selected before this model existed."""
from pathlib import Path
import csv,hashlib,json,zipfile,subprocess,tempfile,time,os
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from edge import pilot,vision
from .pilot_score import binary,iou
from .pilot_train import digest
APP=Path(__file__).resolve().parents[1]
KIT=APP.parents[2]
HIST=APP.parents[1]/'Aislewatch-New-Footage'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(media,out,archive=None,settings=None):
    settings=settings or {}
    media=Path(media)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    controls=read(KIT/'evidence/results.csv')
    zones=json.loads((HIST/'zones.json').read_text())
    files={r["name"]:r for r in read(HIST/'sources.csv')}
    paths={r["file"]:media/r["file"] for r in controls}
    meta=dict(archive_sha256=digest(KIT/'reference/Aislewatch-Tracking-014.zip'),settings=settings,
              detector=digest(APP/'edge/pilot15.npz'),components={p.name:digest(p) for p in (APP/'edge').glob('pilot*.py')})
    assert meta['archive_sha256']=='cc00be7eb6ab2123f9ac6816f11297aa35d3b18f08ccfbaf17cc94cffa36c825'
    details=[]
    def score(r):
        name=r['file']
        scale=lambda rect:[n/m for n,m in zip(rect,(320,180,320,180))]
        z=dict(shelves={k:scale(rect) for k,rect in zones[name]['shelves'].items()})
        if zones[name].get('basket'):z['basket']=scale(zones[name]['basket'])
        begun=time.perf_counter()
        try:
            a=pilot.analyze(paths[name],z['shelves'],z.get('basket'),start_s=float(r['start']),end_s=float(r['end']),**settings)
            signals=a['events']
            (out/(r['case']+'.json')).write_text(json.dumps(a))
            return dict(case=r['case'],cohort=r['cohort'],protocol=r['protocol'],file=name,start=r['start'],end=r['end'],
                          label=r['label'],baseline=int(r['alert']),paths=int(r['path']),
                          pickups=sum(e['kind']=='pickup' for e in signals),review=sum(e['kind']=='review' for e in signals),
                          shelf=sum(e['kind']=='shelf' for e in signals),basket=sum(e['kind'] in ('basket','cart') for e in signals),
                          proposed=a['counts'].get('seeded',0),observed=a['counts'].get('patches',0),
                          samples=a['counts'].get('samples',0)+1,elapsed=round(time.perf_counter()-begun,4),
                          p95_processing_ms=a['p95_processing_ms'],status='ok')
        except (ValueError,vision.VisionError,cv2.error) as exc:
            return dict(case=r['case'],status='failed',message=str(exc))
    with tempfile.TemporaryDirectory(dir=out) as td:
        for k,p in paths.items():
            if digest(p)!=files[k]['sha256']:raise ValueError("Unverified media")
            if k.endswith('.gif'):
                dst=Path(td)/(k+'.mp4')
                subprocess.run([vision.ffmpeg(),'-v','error','-ignore_loop','1','-i',str(p),'-filter_threads','1','-vf',
                        'scale=ceil(iw/2)*2:ceil(ih/2)*2,fps=10','-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-an',str(dst)],check=True)
                paths[k]=dst
        with ThreadPoolExecutor(3) as pool:
            details=list(pool.map(score,controls))
    failed=[r for r in details if r['status']!='ok']
    if failed:
        (out/'incomplete.json').write_text(json.dumps(details,indent=2))
        raise RuntimeError('Incomplete replay. No score. '+str(failed[:4]))
    write(out/'windows.csv',details)
    scores=[]
    for protocol in ('selected','fixed'):
        for group in ('retail','gif','demo','counter_table'):
            subset=[r for r in details if r['protocol']==protocol and r['cohort']==group and r['label'] in ('yes','no')]
            if not subset:continue
            for col in ('baseline','paths','pickups'):
                tp,fn,fp,tn=[sum(r['label']==k and bool(r[col])==v for r in subset) for k,v in [('yes',1),('yes',0),('no',1),('no',0)]]
                metrics=binary(tp,fn,fp,tn)
                metrics['wilson']=json.dumps(metrics['wilson'])
                scores.append(dict(protocol=protocol,group=group,method=col,**metrics))
                if group=='retail':print(protocol,col,tp,fn,fp,tn)
    write(out/'scores.csv',scores)
    meta.update(complete=len(details),purpose='legacy window regression only',review_truth=None,unsupported_cameras='all commercial modes')
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    if archive:reference_boxes(Path(archive),out,settings)
    return scores

def reference_boxes(archive,out,settings):
    plan=json.loads((APP/'tools/pilot_plan.json').read_text())
    if digest(archive)!=plan['real']['archive_sha256']:raise ValueError("Wrong media archive")
    zones=json.loads((APP/'tools/retail-zones.json').read_text())
    labels=read(APP.parent/'Test-Results/Tracking-014/labels/retailaction_visibility.csv')
    train_ids={r["scene"].zfill(6) for r in read(APP/"tools/pilot_boxes.csv")}
    assert not ({r['scene'] for r in labels}&train_ids)
    rows=[]
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory(dir=out) as td:
        for r in labels:
            name=r['scene'];view=int(r['view'])
            p=Path(td)/(name+'.mp4')
            key=next(n for n in z.namelist() if n.endswith(f'/test/{name}/rank{view}_video.mp4'))
            p.write_bytes(z.read(key))
            area=zones[name][view]
            hits=[]
            if area:
                result=pilot.analyze(p,area,**settings)
                tracks=result['tracks']
                (out/('box-'+name+'.json')).write_text(json.dumps(result))
                if r['pickup']=='yes':
                    for track in tracks:
                        matched=[]
                        for phase in ('source','carry'):
                            t=float(r[phase+'_s'])
                            xx,yy,x2,y2=[float(r[phase+'_'+k]) for k in ('x1','y1','x2','y2')]
                            box=[(xx-.21875)/.5625,yy,(x2-xx)/.5625,y2-yy]
                            matched.append([(q[0],iou(box,q[1:])) for q in track['points'] if abs(t-q[0])<=.1])
                        if any(a<b and min(i,j)>=.2 for a,i in matched[0] for b,j in matched[1]):hits.append(track['track_id'])
            rows.append(dict(scene=name,view=view,pickup=r['pickup'],release=r['release'],calibrated=int(bool(area)),
                             paths=len(tracks) if area else '',two_anchors=int(bool(hits)) if area and r['pickup']=='yes' else '',
                             status='diagnostic' if area else 'uncalibrated'))
    write(out/'locations.csv',rows)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('media',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--settings',type=json.loads,default={})
    a=p.parse_args()
    run(a.media,a.out,a.archive,a.settings)
