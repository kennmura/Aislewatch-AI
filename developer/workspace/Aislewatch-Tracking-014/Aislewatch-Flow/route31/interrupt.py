"""Preserve the original sequence. Vary only the later visibility before arrival."""
from pathlib import Path
from tempfile import TemporaryDirectory
from . import before as b,clips as c

CASES=("ordinary","lost","duplicate","other","jump")


def create(home,name):
    if name not in CASES:
        raise ValueError("Generated examples only")
    original=list(c.schedule(name))
    samples=(original[:13]+[[(7,(.54,.26))]]*5+original[13:])[:60]
    path=home/"resumed.mp4"
    c.v._encode([c.frame(points,i) for i,points in enumerate(samples)],path)
    return path


def compare():
    out={}
    for name in CASES:
        with TemporaryDirectory() as tmp:
            home=Path(tmp)
            image=c.decode(create(home,name))
            out[name]=b.baseline(home,name,image)
            print(name,out[name],flush=True)
    return out

if __name__=="__main__":
    import sys
    path=b.HERE/"interrupted.json"
    if len(sys.argv)!=1 or path.exists():
        raise ValueError("Existing or unsupported run")
    b.write(path,compare())
