"""Generate or verify private evidence. No camera inputs or arbitrary media paths."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from . import fixture,audit
from .audit import require


HERE=Path(__file__).resolve().parents[5]/"release/runs/clock19"
ROOT=HERE/"generated"


def stamp():
    files=(Path(__file__),Path(fixture.__file__),Path(audit.__file__),
           Path(__file__).resolve().parent.parent/"storebox19/timeline.py",HERE/"PLAN.md")
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in files}


def save(p,value):
    with p.open("x",encoding="ascii") as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)


def load(p):
    def strict(pairs):
        obj=dict(pairs)
        require(len(obj)==len(pairs),"duplicate key")
        return obj
    require(p.is_file() and p.stat().st_size<=100000,"bad record")
    return json.loads(p.read_text(encoding="ascii"),object_pairs_hook=strict)


def record():
    require(not ROOT.exists(),"preserve existing receipt")
    before=stamp()
    timing,frames=fixture.produce()
    tables=fixture.media(frames)
    report=audit.compare(timing,tables)
    require(before==stamp(),"changed runner")
    ROOT.mkdir(exist_ok=False)
    for name,value in (("source",timing),("tables",tables),("report",report)):
        save(ROOT/(name+".json"),value)
    save(ROOT/"receipt.json",dict(generated=True,files=before,
        inputs={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.json"))}))


def verify():
    receipt=load(ROOT/"receipt.json")
    digests={f:sha256((ROOT/f).read_bytes()).hexdigest() for f in
             ("source.json","tables.json","report.json")}
    require(receipt==dict(generated=True,files=stamp(),inputs=digests),"research receipt mismatch")
    tables=load(ROOT/"tables.json")
    decoded=fixture.media([fixture.pattern(n) for n in range(fixture.N)])
    require(audit.canonical(decoded)==audit.canonical(tables),"changed decoded timestamps or pixels")
    return audit.verify(load(ROOT/"source.json"),tables,load(ROOT/"report.json"))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["verify"]),"expected record or verify")
    if sys.argv[1]=="record":
        record()
    report=verify()
    print(json.dumps(report,indent=2))
