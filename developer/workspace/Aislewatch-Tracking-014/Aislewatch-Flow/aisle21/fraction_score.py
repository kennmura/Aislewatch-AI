"""Verify source-aligned boxes and rejection reasons after C20 replay on fractional MP4."""
import sys
from pathlib import Path
from fractions import Fraction
from aisle18.replay import load,digest,write
from aisle20 import import_score,cadence
from . import fraction as f


def check(pred):
    if load(pred/"freeze.json")!=f.stamp():
        raise ValueError("Changed profile")
    index=load(pred/"predictions.json")
    if set(index)!={tag+str(base) for tag,base,d in f.RUNS_TO_CHECK}:
        raise ValueError("Missing profile")
    rows={}
    for tag,base,duration in f.RUNS_TO_CHECK:
        key=tag+str(base)
        file=pred/(key+".json")
        if digest(file)!=index[key]:
            raise ValueError("Record drift")
        raw=load(file)
        data=raw["observations"]
        if tag in ("tail","drop","over"):
            if data["status"]!="unavailable":
                raise ValueError("Unsupported timing admitted")
            try:
                f.recognize(raw["clock"])
            except ValueError as exc:
                if str(exc)!=data["reason"]:
                    raise ValueError("Changed rejection")
            else:
                raise ValueError("Failed to reproduce rejection")
            rows[key]=dict(reason=data["reason"],sampled=len(raw["clock"]))
            continue
        fps,end=f.recognize(raw["clock"])
        if (end!=duration or data["fps"]!=fps or data["duration"]!=end or raw["source"]!=data["source_sha256"] or
                data["placement"] is not None or data["staff"] is not None or data["commercial_release"] is not False):
            raise ValueError("Invalid receipts")
        timestamps=[r[0] for r in raw["clock"]]
        if len(timestamps)!=base*duration:
            raise ValueError("Missing image")
        for hz in (10,15):
            f.validate(data["stage_clock"][str(hz)],timestamps,hz,duration)
        points={p[0]:p[1:3] for p in data["stage_clock"]["10"]}
        motion={p[0]:p[1:3] for p in data["stage_clock"]["15"]}
        if any(z not in motion.values() for z in data["source_times"]):
            raise ValueError("Unmapped event")
        for tr in data["grid_tracks"]:
            native=[points[round(p[0]*30)] for p in tr["points"]]
            if native!=data["source_points"][tr["item_id"]]:
                raise ValueError("Unmapped boxes")
        # The generator stretches playback by 1001/1000 without adding frames.
        # Product coordinates therefore follow the original generated frame index.
        geometry=import_score.spatial(tag,dict(times=data["source_times"],tracks=data["grid_tracks"]),
                           lambda t:points[round(t*30)][0]/base)
        lead=max(abs(n/float(fps)-n/base) for n in range(len(timestamps)))
        steps=max(abs(r[3]) for grid in data["stage_clock"].values() for r in grid)
        result=dict(actual_duration=float(Fraction(len(timestamps)*1001,base*1000)),
                rounded_fps_max_drift_s=lead,max_sample_offset_s=steps,physical_events=data["source_times"],
                geometry=geometry,model_wall_s=data["elapsed_s"],peak_bytes=data["peak_bytes"])
        if tag=="shelf":
            prior=load(cadence.HERE/"geometry.json")["results"][key]
            result.update(integer_reference_hits=[v["hits"] for v in prior["geometry"]["by_item"].values()],
                          integer_events=prior["events"])
        rows[key]=result
    return dict(rows=rows,source=digest(pred/"predictions.json"),scorer=digest(Path(__file__)),
                generated=True,commercial_release=False)


if __name__=="__main__":
    pred,out=map(Path,sys.argv[1:])
    data=check(pred)
    write(out,data)
    for k,r in data["rows"].items():
        print(k,r.get("reason"),r.get("physical_events"),r.get("max_sample_offset_s"),
              [(z["hits"],z["observed"],round(z["rest"],3)) for z in r.get("geometry",{}).get("by_item",{}).values()])
