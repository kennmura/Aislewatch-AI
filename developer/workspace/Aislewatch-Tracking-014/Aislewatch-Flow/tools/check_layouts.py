"""Leave whole first-frame display categories out, with both cameras held together."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from edge import shelf_evidence as se
from .eval_item_tracks import digest, save
from .train_shelf_evidence import read, fit, metrics


def run(source,layouts,out):
    rows=sorted((r for r in read(source/"item-scenes.csv") if int(r["paired_test"])),
                key=lambda r:r["scene"])
    labels=read(layouts)
    mapping={r["scene"]:r["layout"] for r in labels}
    if len(labels)!=len(rows) or set(mapping)!={r['scene'] for r in rows}:
        raise ValueError("Assign each eligible pair exactly one category.")
    groups=np.array([mapping[r["scene"]] for r in rows])
    features=json.loads((source/"features.json").read_text(encoding="utf8"))
    data=[[features[f"{r['scene'][6:]}_{v}"] for v in (0,1)] for r in rows]
    vectors=np.array([[d[0] for d in pair] for pair in data])
    strength=np.array([[d[1][0] for d in pair] for pair in data])
    y=np.array([int(r["take"]) for r in rows])
    track=np.array([int(r["either"]) for r in rows],bool)
    picked=np.zeros(len(y),bool)
    breakdown={}
    for group in np.unique(groups):
        train=groups!=group
        if len(np.unique(y[train]))!=2:
            raise ValueError("Insufficient training classes.")
        model={"paired":fit(vectors[train].mean(1),y[train])}
        for i in np.flatnonzero(~train):
            picked[i]=se.select(vectors[i],strength[i],model) is not None
        hit=track|picked
        breakdown[str(group)]=dict(scenes=int((~train).sum()),
              pickups=int(y[~train].sum()),flagged_pickups=int((hit&~train&(y==1)).sum()),
              other=int((~train&(y==0)).sum()),flagged_other=int((hit&~train&(y==0)).sum()))
    output=[dict(scene=r['scene'],layout=groups[i],take=int(y[i]),
                 signal=int(picked[i]),review=int(track[i]|picked[i])) for i,r in enumerate(rows)]
    result=dict(layout_sha256=digest(layouts),categories=breakdown,held_out_review=metrics(y,picked|track),
                scope="Visible layout categories only. No store identifiers or separate source corpus.")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"by-layout.csv",output)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("source","layouts","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.source,a.layouts,a.output)
