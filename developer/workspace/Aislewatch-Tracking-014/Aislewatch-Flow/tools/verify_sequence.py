"""Run the frozen experimental mode on separate MNNIT clips, without retaining video."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from edge import behavior, vision, sequence


def init(root):
    global models
    models=behavior.Models(Path(root).resolve())


def run(path):
    detector=behavior.Behavior('sequence',sequence.CALIBRATION,50,models)
    hits=[]
    with TemporaryDirectory() as tmp:
        def event(e):
            assert e['kind']=='handling_pattern'
            media=next(Path(tmp).glob('*.mp4'))
            frames=sum(1 for _ in vision._frames(str(media.resolve()),False,threading.Event()))
            assert frames>0
            media.unlink()
            hits.append(e['offset'])
        vision.run(str(path.resolve()),False,sequence.CALIBRATION,50,Path(tmp),threading.Event(),
                   lambda _:None,event,lambda _:None,cue_detector=detector)
    return [path.stem,int(path.parent.name=='shoplifting'),int(bool(hits)),' '.join(map(str,hits))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actors',type=Path)
    p.add_argument('--models',type=Path,default=behavior.folder())
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2,choices=range(1,7))
    args=p.parse_args()
    distinct={}
    for f in sorted(args.actors.glob('*/*.mp4'),key=lambda f:int(f.stem.split('-')[-1])):
        distinct.setdefault(hashlib.sha256(f.read_bytes()).digest(),f)
    todo=[f for f in distinct.values() if int(f.stem.split('-')[-1])>45]
    if len(distinct)!=179 or len(todo)!=89:
        p.error('Expected complete MNNIT mirror v2.')
    counts=Counter()
    with args.out.open('x',newline='') as out, ProcessPoolExecutor(
                args.workers,initializer=init,initargs=(args.models,)) as pool:
        output=csv.writer(out)
        output.writerow(['recording','acted_concealment','review_cue','seconds'])
        for result in pool.map(run,todo):
            output.writerow(result)
            out.flush()
            counts[tuple(result[1:3])]+=1
    print('Counts by published label, cue present',sorted(counts.items()))


if __name__=='__main__':
    main()
