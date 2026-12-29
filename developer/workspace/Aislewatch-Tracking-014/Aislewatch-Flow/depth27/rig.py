"""Independent static reference veto. Only the small prescribed vertical offset can be corrected."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import sys
import cv2 as cv
import numpy as np
from . import scene as g,study as s,depth as d


def displacement(view,ref):
    if any(type(im) is not np.ndarray or im.shape!=(d.H,d.W) or im.dtype!=np.uint8 for im in (view,ref)):
        return None
    moves=set()
    for x,y in g.ANCHORS:
        patch=ref[y-10:y+11,x-10:x+11]
        if patch.std()<12:
            return None
        region=view[y-38:y+39,x-38:x+39]
        corr=cv.matchTemplate(region,patch,cv.TM_CCOEFF_NORMED)
        if not np.isfinite(corr).all() or corr.max()<.90:
            return None
        i,j=np.unravel_index(corr.argmax(),corr.shape)
        corr[max(i-2,0):i+3,max(j-2,0):j+3]=-1.
        if corr.max()>=.80:
            return None
        moves.add((int(j)-28,int(i)-28))
    if len(moves)!=1:
        return None
    return moves.pop()


def checked(frames,reference):
    for pair in frames:
        if type(reference) is not tuple or len(reference)!=2:
            yield None
            continue
        left=displacement(pair.a,reference[0])
        right=displacement(pair.b,reference[1])
        if left!=(0,0) or right not in ((0,0),(0,-1),(0,1)):
            yield None
        elif right[1]:
            yield replace(pair,b=g.shift(pair.b,0,-right[1]))
        else:
            yield pair


def candidate(case,mode):
    return checked(g.generate(case,mode),g.background())


def evaluate():
    cv.setNumThreads(1)
    start=perf_counter()
    pre=s.load(g.HERE/"before.json")
    if pre!=g.run(g.generate):
        raise ValueError("Changed original")
    out=g.run(candidate)
    after=g.counts(out)
    exact={n:sum(out[k][n]==pre[k]["unchanged"] for k in s.CORE) for n in g.CLEAN}
    violations={n:sum(bool(row[n]["recovered"] or row[n]["removals"] or any(
       flow["state"]!="open" or flow["events"] for flow in row[n]["flows"].values())) for row in out.values())
       for n in g.UNSAFE}
    root=Path(__file__).parent
    return dict(generated=True,hardware=False,commercial_release=False,rows=out,exact=exact,violations=violations,
                counts=after,previous=g.counts(pre),opencv=cv.__version__,numpy=np.__version__,
                plan=s.digest(g.HERE/"PLAN.md"),receipt=s.digest(g.HERE/"before.json"),
                code={f:s.digest(root/f) for f in ("depth.py","scene.py","rig.py","study.py")},
                elapsed_s=perf_counter()-start,peak=s.memory())


if __name__=="__main__":
    path=g.HERE/"after.json"
    if not sys.argv[1:] and not path.exists():
        obj=evaluate()
        s.write(path,obj)
    elif sys.argv[1:]==["--verify"]:
        obj=s.load(path)
        latest=evaluate()
        for k in ("elapsed_s","peak"):
            latest[k]=obj[k]
        if latest!=obj:
            raise ValueError("Rehearsal changed")
    else:
        raise ValueError("No media inputs accepted")
    print(obj["exact"],obj["violations"],"unobservable",obj["counts"][g.LOCAL],obj["elapsed_s"],obj["peak"])
