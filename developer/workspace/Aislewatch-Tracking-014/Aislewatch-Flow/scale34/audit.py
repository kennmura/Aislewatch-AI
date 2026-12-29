"""Count anonymous frame-local matches on the five marked sequences only."""
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv

from arms34 import study, track
from gr28.edges import regions
from gr28.learn import save, read, sha
from gr28.tracks import blobs, overlap
from region32.detect import extractor, candidates

D = study.U / 'scale34'
OUT = D / 'audit.json'
need = study.need
LENGTHS = {'M1E02':209, 'M1E06':29, 'M10E01':32, 'M10E05':7, 'M10E07':22}
DIGESTS = {'long.csv':'776c44d2775bf5857cafb401764991223d04cf5e334eaebd98d604b8b26e5459',
           'review.csv':'9c2a9149f47550ffc809b18294617bd05a55a6a5619ec829e6f04b41fcf8f87f'}
COMBOS = {'color':'c', 'edge':'e', 'mser':'m', 'preview_ce':'ce', 'baseline':'cem',
          'native_color':'C', 'native_edge':'E', 'native_ce':'CE', 'combined':'cemCE'}


def edge_box(d, w, h):
    x, y, a, b = d[:4]
    return (max(0,int(x-a/2)), max(0,int(y-b/2)),
            min(w,int(x+a/2)), min(h,int(y+b/2)))


def detect(frame, engine):
    im = cv.resize(frame,(320,200),interpolation=cv.INTER_AREA)
    edge = regions(im)
    need(all(edge_box(d,320,200) == tuple(d[8]) for d in edge))
    return {'c':[tuple(d[8]) for d in blobs(im)], 'e':[tuple(d[8]) for d in edge],
            'm':[tuple(d[8]) for d in candidates(engine,im)],
            'C':[tuple(d[8]) for d in blobs(frame)],
            'E':[edge_box(d,920,680) for d in regions(frame)]}


def verify_boxes(parts):
    for key, boxes in parts.items():
        w,h = (920,680) if key.isupper() else (320,200)
        need(all(0<=x<r<=w and 0<=y<b<=h for x,y,r,b in boxes))


def compare(parts, reference, grid):
    def project(k,box):
        if grid:
            return track.scale(box,920,680) if k.isupper() else box
        if k.isupper():
            return box
        return tuple(n*s for n,s in zip(box,(920/320,680/200)*2))
    mapped={k:set(project(k,b) for b in v) for k,v in parts.items()}
    good=''.join(k for k,v in mapped.items() if any(overlap(b,reference)>=.30 for b in v))
    counts={name:len(set().union(*(mapped[k] for k in channels))) for name,channels in COMBOS.items()}
    return dict(hit=good, counts=counts)


def summary(rows, mode):
    result={}
    tags=sorted(set(t for r in rows for t in r['tags']))
    for tag in tags:
        group=[r[mode] for r in rows if tag in r['tags']]
        table={}
        for name, channels in COMBOS.items():
            hits=sum(bool(set(row['hit']).intersection(channels)) for row in group)
            table[name]=dict(hits=hits,misses=len(group)-hits,proposals=sum(row['counts'][name] for row in group))
        patterns=dict(Counter(row['hit'] or '-' for row in group))
        exclusive={k:sum(set(row['hit']).intersection('cem')=={k} for row in group) for k in 'cem'}
        gains=sum(bool(set(row['hit']).intersection('CE')) and not set(row['hit']).intersection('ce') for row in group)
        losses=sum(bool(set(row['hit']).intersection('ce')) and not set(row['hit']).intersection('CE') for row in group)
        need(gains-losses == table['native_ce']['hits']-table['preview_ce']['hits'])
        result[tag]=dict(n=len(group),table=table,exclusive=exclusive,patterns=patterns,
                         ce_gains=gains,ce_losses=losses)
    return result


def stamps():
    return dict(study=study.inventory(),script=sha(Path(__file__)),plan=sha(D/'PLAN.md'),opencv=cv.__version__)


def execute():
    cv.setNumThreads(1)
    need(cv.getNumThreads()==1)
    for name,digest in DIGESTS.items():
        need(sha(study.E/name)==digest)
    rows=[]
    hashes={}
    original={(q['case'],int(q['frame'])):tuple(int(q[f]) for f in ('x1','y1','x2','y2'))
              for name in DIGESTS for q in study.rows(study.E/name)}
    need(len(original)==299)
    engine=extractor()
    for k in ('merl1','merl10'):
        file,n,events=study.source(k)
        hashes[k]=sha(file)
        cap=cv.VideoCapture(str(file),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        try:
            need(cap.isOpened() and cap.get(5)==30 and cap.get(7)==n)
            for case,points in events.items():
                need(len(points)==LENGTHS[case])
                need(cap.set(cv.CAP_PROP_POS_FRAMES,min(points)))
                for t,(b,start,visibility) in sorted(points.items()):
                    ok,frame=cap.read()
                    need(ok and frame.shape==(680,920,3) and cap.get(1)==t+1)
                    parts=detect(frame,engine)
                    verify_boxes(parts)
                    orig=original[(case,t)]
                    need(track.scale(orig,920,680)==b)
                    area=(orig[2]-orig[0])*(orig[3]-orig[1])*(320*200)/(920*680)
                    tags=['all',case,visibility,'pickup' if start else 'later','small' if area<=44 else 'larger']
                    rows.append(dict(frame=t,tags=tags,grid=compare(parts,b,True),native=compare(parts,orig,False)))
        finally:
            cap.release()
    need(len(rows)==299)
    return dict(rows=rows,hashes=hashes,stamps=stamps(),qualification=False,training=False,human=False,
                grid=summary(rows,'grid'),native=summary(rows,'native'))


def report(obj):
    need(obj['qualification'] is obj['training'] is obj['human'] is False)
    need(obj['stamps']==stamps() and len(obj['rows'])==299)
    print('mode category n',*COMBOS,'CE gains losses')
    for mode in ('grid','native'):
        need(obj[mode]==summary(obj['rows'],mode))
        for tag,tab in obj[mode].items():
            print(mode,tag,tab['n'],*(tab['table'][k]['hits'] for k in COMBOS),tab['ce_gains'],tab['ce_losses'])
        print('proposals',*(obj[mode]['all']['table'][k]['proposals'] for k in COMBOS))
        print('unique baseline hits',obj[mode]['all']['exclusive'])


if __name__=='__main__':
    arg=sys.argv[1:]
    if arg not in (['--record'],['--verify'],['--repeat']):
        raise SystemExit(2)
    if arg==['--record']:
        need(not OUT.exists())
        result=execute()
        report(result)
        save(OUT,result)
    else:
        result=read(OUT)
        report(result)
        if arg==['--repeat']:
            need(result==execute())
