"""Out-of-domain stress check. The two views have no concealment ground truth."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,threading,subprocess
from edge import behavior,vision

# 600x600 files are pillarboxed into the middle 360 columns. Use the whole
# picture area to measure how often a scene-wide ROI would flag either view.
AREA=[.22,.01,.56,.98]


def setup(root):
    global models
    models=behavior.Models(root)


def frames(path):
    return int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(path)]))


def process(root):
    data=json.loads((root/'metadata.json').read_text())['content']['action_cam']
    times=[data['rank'+str(i)]['frame_timestamps'] for i in (0,1)]
    if not times[0] or times[0]!=times[1]:
        return 'unverified'
    hits=[]
    sizes=[]
    for rank in (0,1):
        source=root/f'rank{rank}_video.mp4'
        if frames(source)!=len(times[0]):
            return 'unverified'
        det=behavior.Behavior('sequence',AREA,50,models)
        found=False
        n=0
        for raw in vision._frames(str(source.resolve()),False,threading.Event()):
            if det.step(raw,n):
                found=True
            n+=1
        hits.append(int(found))
        sizes.append(n)
    return 'short' if min(sizes)<20 else 'view0=%d view1=%d'%tuple(hits)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',type=Path)
    p.add_argument('--models',type=Path,default=behavior.folder())
    p.add_argument('--workers',type=int,default=2,choices=range(1,7))
    a=p.parse_args()
    ids=(Path(__file__).resolve().parents[1]/'tests/retail-ids.txt').read_text().split()
    totals=Counter()
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(a.models.resolve(),)) as pool:
        for i,res in enumerate(pool.map(process,[a.test/s for s in ids]),1):
            totals[res]+=1
            if i%30==0:
                print(i,flush=True)
    print('Per paired scene, generic image-area ROI, no theft labels',dict(sorted(totals.items())))
