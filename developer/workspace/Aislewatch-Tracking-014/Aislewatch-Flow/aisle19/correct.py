"""Locked quality-policy inference. Only checks approved archived inputs."""
from pathlib import Path
from itertools import chain
import sys,time
import cv2 as cv
import numpy as np
from aisle18 import measure as m
from aisle18.replay import load,write,digest,inputs,CASES,memory
from . import quality,refine,combine,shape,track


def validate(fit,policy,raw):
    files = load(policy/"manifest.json")["sha256"]
    if (set(files)!={"freeze.json","policy.npz","operating.json",*(s+".json" for s in quality.GROUPS)}
          or any(digest(policy/key)!=d for key,d in files.items()) or
          load(policy/"freeze.json")!=quality.stamp(fit)):
        raise ValueError("Quality model or calibration changed")
    return dict(study=quality.stamp(fit),policy=digest(policy/"manifest.json"),
        raw=digest(raw/"predictions.json"),modules={p.__name__:digest(Path(p.__file__))
        for p in (refine,combine,track)},code=digest(Path(__file__)))


def choose(rows,keys,x,d,trees,cut):
    p = quality.predict(trees,x)
    proposals = {tr["item_id"]:tr["proposal"] for tr in rows}
    whole = quality.averaged(p,keys,proposals)
    per_item = {k:float(v) for (k,n),v in zip(keys,whole,strict=True)}
    return dict(keys=keys,delta=d.tolist(),predicted=p.tolist(),averages=per_item,
                cut=cut,modified=sorted(k for k,v in per_item.items() if v>cut))


def run(media,fit,policy,raw,out):
    shape.setup()
    receipt = validate(fit,policy,raw)
    net,_,_ = shape.restore(fit)
    cut = load(policy/"operating.json")["cut"]
    with np.load(policy/"policy.npz",allow_pickle=False) as z:
        trees = dict(z)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"freeze.json",receipt)
    for k,(end,_) in CASES.items():
        start = time.perf_counter()
        file,_ = inputs(media,k)
        rows, = [rows for name,rows,_ in combine.routes(raw,k) if name=="joint"]
        images,keys = track.patches(file,end,rows)
        x,d = quality.features(net,images,keys)
        data = choose(rows,keys,x,d,trees,cut)
        data.update(source_sha256=digest(file),elapsed_s=time.perf_counter()-start,
                    peak_bytes=memory(),alerts=False,staff=None,placement=None,commercial_release=False)
        write(out/(k+".json"),data)
        print(k,data["modified"],data["elapsed_s"],data["peak_bytes"],flush=True)
    if validate(fit,policy,raw)!=receipt:
        raise ValueError("Changed inputs")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(k,fit,policy,raw,folder):
    if validate(fit,policy,raw)!=load(folder/"freeze.json"):
        raise ValueError("Stale comparison")
    data = m.verified(folder,k)
    (rows,times), = [(r,t) for name,r,t in combine.routes(raw,k) if name=="joint"]
    yield "J19",rows,times
    lookup = {(tr["item_id"],round(p[0]*10)):(tr["item_id"],p[0])
              for tr in rows for p in tr["points"] if p[1] is not None}
    keys = list(map(tuple,data["keys"]))
    d = np.array(data["delta"])
    p = np.array(data["predicted"])
    proposals = {tr["item_id"]:tr["proposal"] for tr in rows}
    whole = quality.averaged(p,keys,proposals)
    cut = load(policy/"operating.json")["cut"]
    if (len(set(keys))!=len(keys) or set(keys)!=set(lookup) or d.shape!=(len(keys),4)
          or not np.isfinite(d).all() or not np.isfinite(p).all() or data["cut"]!=cut
          or not all(data["averages"][name]==v for (name,n),v in zip(keys,whole,strict=True))):
        raise ValueError("Missing or invalid offsets")
    for name,flag in (("all",np.ones(len(keys),bool)),("whole",whole>cut),("individual",p>cut)):
        delta = {lookup[key]:off for key,off,apply in zip(keys,d,flag,strict=True) if apply}
        result = []
        for r in rows:
            points = []
            for obs in r["points"]:
                key = (r["item_id"],obs[0])
                if key in delta:
                    box = refine.corrected(obs[1:5],delta[key])
                    obs = [obs[0],*box,obs[-1] if box[0] is not None else 0.]
                points.append(obs)
            result.append(dict(r,points=points))
        yield name,track.inclusive(result,rows),times


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
