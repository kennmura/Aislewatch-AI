"""Given the marked pickup frame, how often does optical flow reach the carry box?

Run python -m tools.check_guided ARCHIVE VISIBILITY_CSV fresh-output.csv
Only source time and source box are fed to the guided tracker. There is no
second mark, endpoint selection, automatic pickup or destination inference.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2
from .check_visibility import annotations, point_score, MIN_IOU, TOLERANCE
from .eval_item_tracks import ARCHIVE, digest
from edge.follow_mark import load_frames, follow, W, H, FPS


def run(archive,labels,out):
    cv2.setNumThreads(1)
    if digest(archive)!=ARCHIVE:
        raise ValueError("Use the original Video Edition.")
    rows=[]
    with TemporaryDirectory() as folder, ZipFile(archive) as videos:
        for ref in annotations(labels):
            if ref['pickup']!='yes':
                continue
            suffix=f"Videos/test/{ref['scene']}/rank{ref['view']}_video.mp4"
            key,=[k for k in videos.namelist() if k.endswith(suffix)]
            temp=Path(folder)/"sample.mp4"
            temp.write_bytes(videos.read(key))
            frames=load_frames(temp,0,24)
            time,(x,y,r,b)=ref['targets']['source']
            index=int(time*FPS+.5)
            box=(round(x*W),round(y*H),round((r-x)*W),round((b-y)*H))
            track=follow(frames,index,box)
            data=dict(scene=ref['scene'],view=ref['view'],start_s=index/FPS,
                      end_s=max(track)/FPS,observations=len(track))
            for key in ('carry','destination'):
                if key not in ref['targets']:
                    data.update({key+'_'+k:'' for k in ('s','observed','center','iou','hit')})
                    continue
                time,target=ref['targets'][key]
                k=int(time*FPS+.5)
                ok=k in track and abs(k/FPS-time)<=TOLERANCE+1e-9
                inside,iou=False,0.
                if ok:
                    x,y,w,h=track[k]
                    inside,iou=point_score(target,[k/FPS,x/W,y/H,w/W,h/H])
                data.update({key+'_s':round(time,3),key+'_observed':int(ok),
                             key+'_center':int(inside),key+'_iou':round(iou,4),
                             key+'_hit':int(inside and iou>=MIN_IOU)})
            rows.append(data)
    with out.open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(sum(r['carry_hit'] for r in rows),"of",len(rows),"matched at carry after supplying the pickup.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","labels","output"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    run(args.archive,args.labels,args.output)
