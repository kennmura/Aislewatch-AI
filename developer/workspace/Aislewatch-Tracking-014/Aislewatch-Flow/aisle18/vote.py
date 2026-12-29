"""Choose a single complete visual proposal without a truth input."""
from pathlib import Path
import time,sys
from aisle16.history import as_size
from aisle16.follow import iou
from .replay import STUDY,CASES,load,write,digest,collisions,memory
from .measure import verified,compute,output

METHODS = ("history","patches","moving")
FILTER = "repeats"


def choose(tracks,consensus):
    if not tracks or len({(t["item_id"],t["proposal"]) for t in tracks})!=1:
        raise ValueError("Incompatible candidates")
    when = tracks[0]["proposal"]
    observations = []
    for tr in tracks:
        rows = {round(p[0]*10):p for p in tr["points"]
                if p[1] is not None and -1.<=p[0]-when<=2.}
        observations.append(rows)
    scores = []
    for i,points in enumerate(observations):
        confidence = sum(p[5] for p in points.values())
        support = 0.
        if consensus:
            for j,other in enumerate(observations):
                if j==i:
                    continue
                support += sum(iou(as_size(points[t][1:5]),as_size(other[t][1:5]))
                               for t in points.keys() & other.keys())/(len(tracks)-1)
        scores.append((confidence+support)/31)
    return max(range(len(scores)),key=lambda i:scores[i]),scores


def stamp():
    return dict(code=digest(Path(__file__)),plan=digest(STUDY/"ENSEMBLE-PLAN.md"),
                inputs={k:digest(STUDY/k/"predictions.json") for k in (*METHODS,FILTER)})


def pools(name):
    result = {}
    for tag in METHODS:
        data = verified(STUDY/tag,name)
        if data.get("missing"):
            raise ValueError("Missing alternatives")
        rows = {tr["item_id"]:tr for tr in data["tracks"]}
        if len(rows)!=len(data["tracks"]) or (result and rows.keys()!=result[METHODS[0]].keys()):
            raise ValueError("Changed proposals")
        result[tag] = rows
    return result


def run(out):
    out.mkdir(exist_ok=False,parents=True)
    receipt = stamp()
    write(out/"freeze.json",receipt)
    for name in CASES:
        start = time.perf_counter()
        tracks = pools(name)
        marks = verified(STUDY/FILTER,name)
        picks = {}
        for n in (2,3):
            for consensus in (False,True):
                selected = {}
                for key,m in marks["marks"].items():
                    if m["earlier"] or m["carried_in"]:
                        continue
                    options = [tracks[k][key] for k in METHODS[:n]]
                    i,scores = choose(options,consensus)
                    selected[key] = dict(method=METHODS[i],scores=scores)
                picks[("agreement" if consensus else "confidence")+str(n)] = selected
        write(out/(name+".json"),dict(source_sha256=marks["source_sha256"],picks=picks,
              elapsed_s=time.perf_counter()-start,research_only=True,staff=None,peak=memory()))
    if receipt!=stamp():
        raise ValueError("Inputs changed")
    write(out/"predictions.json",{k:digest(out/(k+".json")) for k in CASES})


def variants(folder,name):
    if stamp()!=load(folder/"freeze.json"):
        raise ValueError("Source mismatch")
    table = pools(name)
    for tag,picks in verified(folder,name)["picks"].items():
        rows = [table[r["method"]][key] for key,r in picks.items()]
        yield tag,collisions(rows),[t["proposal"] for t in rows]


def score(folder,out):
    output(out,compute(lambda k:variants(folder,k)))


if __name__=="__main__":
    {"run":run,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
