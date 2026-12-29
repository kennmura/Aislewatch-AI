"""Run fixed, video-only action and nuisance checks. No network, accounts or phone calls.
Usage: python -m tools.real_eval <directory with actors and test> --models <dir> --out <new.jsonl>
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import json
import hashlib
import threading

from edge import behavior as b, vision as v


def init(folder):
    global models
    models=b.Models(Path(folder).resolve())


def run(path):
    path=Path(path)
    # Same settings across classes. No coordinates, timestamps or face data from labels.
    paired=path.name in ('rank0_video.mp4','rank1_video.mp4')
    area=[0.,0.,1.,1.] if paired else [.535,.34,.24,.56]
    trial=b.Behavior('interaction',area,50,models)
    baseline=v.Detector(area,50)
    old,new=[],[]
    count=0
    for i,raw in enumerate(v._frames(str(path.resolve()),False,threading.Event())):
        count+=1
        a=baseline.step(v._pixels(raw),i)
        c=trial.step(raw,i)
        if a: old.append(a)
        if c: new.append(c)
    for algo,rows in ((baseline,old),(trial,new)):
        event=algo.finish()
        if event: rows.append(event)
    def listing(items):
        return [[row["kind"],row["offset"]] for row in items]
    result=dict(source=path.parent.name+"/"+path.name,paired=paired,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),samples=count,
                pose_samples=trial.pose_frames,bag_samples=trial.bag_frames,
                previous=listing(old),current=listing(new))
    if paired:
        m=json.loads((path.parent/'metadata.json').read_text())["content"]
        acts=m["labels"]["action"]
        result["actions"]=[a["label"] for a in acts]
        result["positive"]=any(a['label']=='take' for a in acts)
        a,c=[m["action_cam"][r]["frame_timestamps"] for r in ("rank0","rank1")]
        result["timestamps"]=bool(a and a==c)
    else:
        result["positive"]=path.parent.name=="shoplifting"
    return result


def metrics(rows):
    def cues(row):
        return any(k in ('hand_to_bag','hand_to_body') for k,t in row["current"])
    def table(cases, names):
        print(len(cases), "samples. Keys are label then prediction. 1 = positive.")
        for title,predict in names:
            print(title,dict(sorted(Counter(str(int(row["positive"]))+str(int(bool(predict(row)))) for row in cases).items())))
    distinct={}
    for r in rows:
        if not r['paired']:
            distinct.setdefault(r['sha256'],r)
    actors=list(distinct.values())
    if actors:
        tests=[("baseline any motion",lambda r:r['previous']),("new any activity",lambda r:r['current']),
            ("review cue",cues),("pose present",lambda r:r['pose_samples'])]
        print('Actor recordings. Flag = body or bag review cue. Any motion is a broad comparison only.')
        table(actors,tests)
        print("Excluding three calibration previews")
        table([r for r in actors if r['source'] not in ('normal/normal-1.mp4','normal/normal-11.mp4',
                    'shoplifting/shoplifting-11.mp4')],tests)
    pairs={}
    for row in rows:
        if row['paired']:
            pairs.setdefault(row['source'].split('/')[0],[]).append(row)
    if pairs:
        assert all(len(pair)==2 for pair in pairs.values())
        records=[dict(positive=a["positive"],times=a["timestamps"],
           a=bool(a["current"]),b=bool(c["current"]),prior=bool(a["previous"] or c["previous"]),
           cue=bool(cues(a) or cues(c))) for a,c in map(sorted_by_rank,pairs.values())]
        print("Retail pairs. Label = at least one take. Prediction = any activity in the clip.")
        for subset in (records,[r for r in records if r["times"]]):
            table(subset,[("baseline either",lambda r:r["prior"]),("view 0",lambda r:r["a"]),
             ("view 1",lambda r:r["b"]),("either",lambda r:r["a"] or r["b"]),
             ("both",lambda r:r["a"] and r["b"]),("review cue either",lambda r:r["cue"])])


def sorted_by_rank(pair):
    return sorted(pair,key=lambda x:x["source"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path,default=b.folder())
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2,choices=range(1,7))
    p.add_argument('--summary',action='store_true')
    args=p.parse_args()
    if args.summary:
        return metrics([json.loads(x) for x in args.out.read_text().splitlines()])
    paths=sorted((args.root/'actors').glob("*/*.mp4"))+sorted((args.root/'test').glob("*/rank[01]_video.mp4"))
    if not paths: p.error("Expected locally authorized recordings under actors/ or test/.")
    records=[]
    with args.out.open('x') as f, ProcessPoolExecutor(max_workers=args.workers,
        initializer=init,initargs=(args.models,)) as pool:
        for r in pool.map(run,paths):
            records.append(r)
            f.write(json.dumps(r)+"\n")
            f.flush()
            if len(records)%20==0:print(len(records),"/",len(paths),flush=True)
    metrics(records)


if __name__=="__main__":
    main()
