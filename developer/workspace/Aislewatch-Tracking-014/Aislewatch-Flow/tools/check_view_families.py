"""Sensitivity to repeated backgrounds. Verify input archive and fit once per held-out family.

Group two scenes if a view from each shares 16+ highly correlated, textured
tiles spread over 3+ sectors. Take the transitive closure. This is a heuristic
for repeated fixed views, not ground truth for stores or recording sessions.
No image data is saved. Run after tools.eval_item_tracks.
"""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile
import cv2
import numpy as np
from edge import vision, shelf_evidence as se
from .eval_item_tracks import ARCHIVE, digest, save
from .train_shelf_evidence import read, fit, metrics


def tiles(file):
    with closing(vision._frames(str(file),False,Event())) as stream:
        raw=next(stream)
    a=np.frombuffer(raw,np.uint8,count=vision.W*vision.H).reshape(360,640)
    # Central square of the padded 16:9 frame. 15 x 15 grid of 12 px tiles.
    gray=cv2.resize(a[:,140:500],(180,180),interpolation=cv2.INTER_AREA)
    g=gray.reshape(15,12,15,12).transpose(0,2,1,3).reshape(225,144).astype('float32')
    g-=g.mean(1,keepdims=True)
    norm=np.linalg.norm(g,axis=1,keepdims=True)
    return np.where(norm>=12*12,g/np.maximum(1,norm),0.)


def families(feats):
    # Standardized correlation for corresponding tile locations only.
    n=len(feats)//2
    group=np.arange(n)
    links=0
    for i in range(2*n):
        if i<2:
            continue
        sims=np.einsum("ij,kij->ki",feats[i],feats[:2*(i//2)])
        hits=(sims>.92)
        sectors=hits.reshape(-1,3,5,3,5).any(axis=(2,4)).sum(axis=(1,2))
        for j in np.flatnonzero((hits.sum(1)>=16)&(sectors>=3)):
            a,b=group[i//2],group[j//2]
            links+=1
            if a!=b:
                group[group==max(a,b)]=min(a,b)
    return group,links


def run(archive,source,out):
    cv2.setNumThreads(1)
    if digest(archive)!=ARCHIVE:
        raise ValueError("Use the original Video Edition.")
    rows=sorted((r for r in read(source/"item-scenes.csv") if int(r["paired_test"])),
                key=lambda r:r["scene"])
    codes=[r["scene"][6:] for r in rows]
    features=json.loads((source/"features.json").read_text(encoding="utf8"))
    data=[[features[f"{k}_{v}"] for v in (0,1)] for k in codes]
    vectors=np.array([[d[0] for d in pair] for pair in data])
    strength=np.array([[d[1][0] for d in pair] for pair in data])
    y=np.array([int(r["take"]) for r in rows])
    track=np.array([int(r["either"]) for r in rows],bool)
    frames=[]
    with ZipFile(archive) as z,TemporaryDirectory() as tmp:
        for k in codes:
            for rank in range(2):
                suffix=f"Videos/test/{k}/rank{rank}_video.mp4"
                key,=[p for p in z.namelist() if p.endswith(suffix)]
                file=Path(tmp)/"view.mp4"
                file.write_bytes(z.read(key))
                frames.append(tiles(file))
    group,links=families(np.stack(frames))
    picks=np.zeros(len(y),bool)
    for fam in np.unique(group):
        train=group!=fam
        if len(np.unique(y[train]))!=2:
            raise ValueError("Insufficient training classes with this view excluded.")
        model={"paired":fit(vectors[train].mean(1),y[train])}
        for i in np.flatnonzero(~train):
            picks[i]=se.select(vectors[i],strength[i],model) is not None
    output=[dict(scene=r['scene'],background_group=codes[group[i]],take=int(y[i]),
                 signal=int(picks[i]),review=int(track[i]|picks[i])) for i,r in enumerate(rows)]
    result=dict(families=len(np.unique(group)),linked_views=links,largest_family=int(np.bincount(group).max()),
                negative_families=len(set(group[y==0])),held_out_review=metrics(y,picks|track),
                scope="Heuristic fixed-view grouping, same collection. No verified store separation.")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"by-background.csv",output)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("archive","source","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.archive,a.source,a.output)
