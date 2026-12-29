"""D22 fixed 2x2 comparison on two retired inputs. Never trains, assigns labels or outputs staff calls."""
from contextlib import ExitStack
import copy,sys,time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import numpy as np
from aisle18.replay import CASES,digest,inputs,load,memory,write
from aisle18 import nano,measure
from aisle19 import full,quality
from aisle20 import fast,imports
from aisle21 import parallel
from . import procedural as p

ARMS=("original","geometry","locator","both")


def stamp(fit,policy):
    if (load(fit/"start.json")!=p.config() or load(policy/"freeze.json")!=p.policy_stamp(fit) or
        load(policy/"operating.json")["source"]!="calibration"):
        raise ValueError("Unexpected model lineage")
    for name,h in load(policy/"manifest.json")["sha256"].items():
        if digest(policy/name)!=h:
            raise ValueError("Changed policy")
    return dict(code=digest(Path(__file__)),plan=digest(p.HERE/"PLAN.md"),arms=list(ARMS),
                reference=parallel.stamp(),new_model=digest(fit/"fit.json"),
                new_policy=digest(policy/"manifest.json"),original=digest(full.HERE/"native"/"predictions.json"),
                parameters=p.config(),alerts=False,commercial_release=False)


def fingerprint(tree):
    return (tree.shape,tree.dtype.str,sha256(tree.tobytes()).hexdigest())


def frozen_match(live,saved,reference):
    # support.local returns a sorted set of (track, time) pairs. JSON stores
    # these as arrays. No other native field is permitted to change representation.
    if any(type(v) is not tuple or len(v)!=2 for v in live["blocked"]):
        return False
    canonical=dict(live,blocked=[list(v) for v in live["blocked"]])
    return canonical==saved and fast.same_payload(saved,reference)


def pair(media,zones,end,config):
    """Reuse only identical image-dependent inputs within one session."""
    params,locators,corrections=config
    results={}
    jobs=[]
    sources=digest(media)
    basis={}
    orig_weak=full.body.analyze
    orig_extra=full.joint.alternatives
    orig_patches=full.track.patches
    orig_flow=fast.flow.replay
    weak={}
    raw={}
    def replay(file,stop,rate,tracker,seeds):
        if file!=media or stop!=end or tracker is not params:
            raise ValueError("Cross-session worker")
        return parallel.replay(media,end,rate,params,seeds,jobs)
    def crossings(file,shelves,seconds,cancel):
        if file!=media or shelves!=zones or seconds!=end or cancel.is_set():
            raise ValueError("Cross-session detector")
        if "data" not in raw:
            raw["data"]=orig_flow(file,shelves,seconds,cancel)
        return copy.deepcopy(raw["data"])
    def body(file,shelves,events,seconds,tracker):
        if file!=media or shelves!=zones or seconds!=end or tracker is not params:
            raise ValueError("Cross-session pair")
        if not weak:
            weak.update(events=copy.deepcopy(events),data=orig_weak(file,shelves,events,seconds,tracker))
        if weak["events"]!=events:
            raise ValueError("Proposals changed between locator arms")
        return copy.deepcopy(weak["data"])
    def timing(file,shelves,seconds,tracker,trees):
        if file!=media or shelves!=zones or seconds!=end or tracker is not params:
            raise ValueError("Cross-session timing")
        if "strong" not in basis:
            base,pool,_,_=fast.strong(file,shelves,seconds,tracker,trees)
            basis.update(strong=(base,pool),tree=fingerprint(trees))
        if fingerprint(trees)!=basis["tree"]:
            raise ValueError("Unexpected localization weights")
        return copy.deepcopy(basis["strong"])
    def extras(file,shelves,seconds,tracker,trees,base,marks):
        if (file!=media or shelves!=zones or seconds!=end or tracker is not params or
                fingerprint(trees)!=basis["tree"] or base!=basis["strong"][0] or marks!=weak["data"]):
            raise ValueError("Alternate inputs changed")
        if "extra" not in basis:
            basis["extra"]=orig_extra(file,shelves,seconds,tracker,trees,base,marks)
        return copy.deepcopy(basis["extra"])
    def patches(file,seconds,paths):
        if file!=media or seconds!=end:
            raise ValueError("Image inputs changed")
        if "paths" not in basis:
            basis.update(paths=copy.deepcopy(paths),crops=orig_patches(file,seconds,paths))
        if basis["paths"]!=paths:
            raise ValueError("Changed tracks")
        return copy.deepcopy(basis["crops"])
    with ExitStack() as scope:
        for obj,key,value in ((nano,"replay",replay),(fast.flow,"replay",crossings),(full,"timing",timing),
               (full.body,"analyze",body),(full.joint,"alternatives",extras),(full.track,"patches",patches)):
            scope.enter_context(patch.object(obj,key,value))
        for i,trees in enumerate(locators):
            basis.clear()
            for j,correction in enumerate(corrections):
                label=ARMS[2*i+j]
                data=full.analyze(media,zones,end,params,trees,*correction)
                if data["source_sha256"]!=sources or data["commercial_release"] is not False or data["placement"] is not None:
                    raise ValueError("Unexpected result")
                results[label]=data
                print(label,len(data["tracks"]),data["elapsed_s"],flush=True)
    if digest(media)!=sources:
        raise ValueError("Source changed")
    return results,jobs


def run(media,models,fit,policy,target):
    receipt=stamp(fit,policy)
    params,old,net,trees,cut=imports.init(models)
    net2,_,_=p.restore(fit)
    with np.load(fit/"locator.npz",allow_pickle=False) as weights:
        new=weights["patch"]
    with np.load(policy/"policy.npz",allow_pickle=False) as model:
        forest=dict(model)
    degree=load(policy/"operating.json")["cut"]
    if fingerprint(new)==fingerprint(old):
        raise ValueError("Locator unchanged")
    target.mkdir(exist_ok=False)
    write(target/"freeze.json",receipt)
    experiments={}
    for key,(end,_) in CASES.items():
        path,zones=inputs(media,key)
        start=time.perf_counter()
        data,jobs=pair(path,zones,end,(params,[old,new],[(net,trees,cut),(net2,forest,degree)]))
        result=dict(jobs=jobs,source_sha256=digest(path),elapsed_s=time.perf_counter()-start,
                    peak_bytes=memory(),results=data,commercial_release=False)
        write(target/(key+".json"),result)
        saved=load(target/(key+".json"))["results"]
        if not frozen_match(data["original"],saved["original"],measure.verified(full.HERE/"native",key)):
            raise ValueError("Original decisions changed")
        initial=load(p.HERE/"native"/(key+".json"))["results"]
        if list(initial)!=list(ARMS) or any(not frozen_match(data[arm],saved[arm],initial[arm]) for arm in ARMS):
            raise ValueError("Repeat predictions changed")
        experiments[key]=digest(target/(key+".json"))
        print(key,"verified",result["elapsed_s"],flush=True)
    nano.config(models,2)
    if stamp(fit,policy)!=receipt:
        raise ValueError("Frozen parameters changed")
    write(target/"predictions.json",experiments)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
