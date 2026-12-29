"""Source time and generated geometry audit, after all camera-rate predictions."""
from pathlib import Path
import sys
from aisle18.replay import load,digest,write
from . import imports,import_score,cadence


def evaluate(pred):
    files=load(pred/"predictions.json")
    if load(pred/"freeze.json")!=cadence.stamp() or set(files)!={s+str(f) for s,f in cadence.SHOTS}:
        raise ValueError("Changed setup or omitted camera")
    result={}
    for tag,fps in cadence.SHOTS:
        name=tag+str(fps)
        source=pred/(name+".json")
        if digest(source)!=files[name]:
            raise ValueError("Prediction digest changed")
        r=load(source)
        if r["staff"] is not None or r["placement"] is not None or r["commercial_release"] is not False:
            raise ValueError("Operational outcome")
        if r["status"]=="unavailable":
            result[name]=dict(reason=r["reason"])
            continue
        if tag=="missing" or r["fps"]!=fps or r["duration"]!=10:
            raise ValueError("Invalid admission")
        grid=r["stage_clock"]
        for hz in (10,15):
            reference=cadence.grid(fps,10,hz)
            for origin,restored in zip(reference,grid[str(hz)],strict=True):
                if origin[:2]!=restored[:2] or any(abs(a-b)>1e-6 for a,b in zip(origin[2:],restored[2:],strict=True)):
                    raise ValueError("Changed source clock")
        pts={q[0]:q[1:3] for q in grid["10"]}
        timeline={q[0]:q[1:3] for q in grid["15"]}
        for idx,t in r["source_times"]:
            if abs(idx/fps-t)>1e-6 or [idx,t] not in timeline.values():
                raise ValueError("Missing event time mapping")
        for tr in r["grid_tracks"]:
            times=[pts[round(p[0]*30)] for p in tr["points"]]
            if times!=r["source_points"][tr["item_id"]]:
                raise ValueError("Changed observation time")
        if fps==30:
            control=load(imports.HERE/"pred"/"shelf.json")
            if control["tracks"]!=r["grid_tracks"] or control["times"]!=[t for i,t in r["source_times"]]:
                raise ValueError("Native parity failed")
        data=import_score.spatial(tag,dict(tracks=r["grid_tracks"],times=r["source_times"]),
                                  lambda t:pts[round(t*30)][1])
        result[name]=dict(geometry=data,offset=max(abs(p[3]) for v in grid.values() for p in v),
                          wall_s=r["elapsed_s"],peak_bytes=r["peak_bytes"],events=r["source_times"])
    return dict(results=result,code=digest(Path(__file__)),scorer=digest(Path(import_score.__file__)),
                generated=True,release=False,predictions=digest(pred/"predictions.json"))


if __name__=="__main__":
    pred,out=map(Path,sys.argv[1:])
    report=evaluate(pred)
    write(out,report)
    for name,r in report["results"].items():
        print(name,r.get("reason"),r.get("events"),r.get("offset"),
              [(v["hits"],v["observed"],round(v["rest"],3)) for v in r.get("geometry",{}).get("by_item",{}).values()])
