"""Reconcile the raw J19 run with all earlier isolated jobs. Never credit unseen contact."""
from pathlib import Path
import sys
from aisle18 import measure as m, sensitivity
from aisle18.replay import ROOT,STUDY,CASES,write,load,digest
from aisle18.placement import Zone
from . import joint,boundary
from .pairs import isolate,consensus
from .repeat import reconcile,Frame


def choose(data):
    """One-to-one symmetric whole-trajectory selection, based only on sealed tracks."""
    indices = {i:[] for pair in data["pairs"] for i in pair}
    for name in joint.ARMS:
        for tr in data["extras"][name]:
            i = int(tr["item_id"].rsplit("-",1)[1])
            indices[i].append(tr)
    return [r for i,j in data["pairs"] for r in consensus.select(indices[i],indices[j])]


def unobserved(k):
    raw = m.verified(STUDY/"rerun",k)
    zones = [Zone(z["id"],z["kind"],tuple(z["box"])) for z in load(ROOT/(k+"-zones.json"))]
    series = (Frame(t/10,(),None,None) for t in range(5,CASES[k][0]*10))
    replay = reconcile(raw,zones,series,source_sha256=raw["source_sha256"])
    if replay["fresh"] or replay["removals"] or replay["retained"]!=raw["retained"]:
        raise ValueError("Unobserved re-acquisition")
    return dict(total=len(raw["tracks"]),kept=len(raw["retained"]),recovered=0,removals=0)


def routes(folder,k):
    if load(folder/"freeze.json")!=joint.stamp():
        raise ValueError("Changed inputs")
    data = m.verified(folder,k)
    parent = m.verified(STUDY/"compound",k)
    for name in parent:
        if name not in {"elapsed_s","peak_bytes"} and data["base"][name]!=parent[name]:
            raise ValueError("Original visual paths not reproduced")
    rows = data["base"]["tracks"]
    base = [tr["proposal"] for tr in rows]
    yield "B19",boundary.exclusive(rows)[0],base
    for name,extra,times in isolate.additions(isolate.HERE/"only",k):
        if data["extras"][name]!=extra or data["times"]!=times:
            raise ValueError("Different weak tracks")
        kept,cuts = boundary.exclusive(rows+extra)
        if cuts!=data["cuts"][name]:
            raise ValueError("Different conflict boundaries")
        yield name,kept,base+times
    chosen = choose(data)
    if (chosen,data["times"])!=consensus.propose(isolate.HERE/"only",k):
        raise ValueError("Changed consensus")
    yield "joint",boundary.exclusive(rows+chosen)[0],base+data["times"]


def analyze(folder):
    all_tracks = {k:list(routes(folder,k)) for k in CASES}
    scores = m.compute(lambda k:all_tracks[k])
    labels = {k:m.read(ROOT/(k+"-items.csv")) for k in CASES}
    known,_ = m.reviews(sum(labels.values(),[]))
    boxes = {"primary":known,"nearest":known,"strict":known}
    for reader in ("A","B"):
        raw = m.reading(m.read(m.LABELS/(reader+".csv")),set(known))
        boxes[reader] = {z:box for z,(_,box) in raw.items()}
    hits = {}
    for k,groups in all_tracks.items():
        for name,tracks,_ in groups:
            result = hits.setdefault(name,{b:[] for b in boxes})
            for b,locations in boxes.items():
                result[b].extend(sensitivity.assess(labels[k],tracks,locations,
                                .35 if b=="strict" else .30,b=="nearest"))
    for name in ("B19","joint"):
        print(name,{n:len(d) for n,d in hits[name].items()})
    return scores,dict(verified_reproduction=True,research_only=True,independent_test=False,
            code=digest(Path(__file__)),selector=digest(Path(consensus.__file__)),
            raw=digest(folder/"predictions.json"),status="NO-GO",same_window=hits,
            unsupported_contact={k:unobserved(k) for k in CASES},placement=None,staff=None)


def report(folder,out):
    scores,details = analyze(folder)
    m.output(out,scores)
    write(out/"details.json",details)


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
