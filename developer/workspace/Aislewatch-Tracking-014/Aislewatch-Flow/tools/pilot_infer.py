"""One-way paired replay for single-camera evaluation. See docs/PILOT-INFER.md."""
from contextlib import contextmanager,closing
from itertools import islice
from pathlib import Path
from threading import Event
import argparse
import importlib
import json
import platform
import sys
import tempfile
import zipfile

from edge import codec,pilot,pilot_features
from . import pilot_seal as custodian
from .pilot_data import digest,local,require
from .pilot_score import number,vector


def hardware():
    import cv2,numpy
    return dict(system=platform.system(),architecture=platform.machine(),python=platform.python_version(),
                numpy=numpy.__version__,opencv=cv2.__version__,ffmpeg=digest(codec.ffmpeg()))


@contextmanager
def reference(path,temp):
    """Import the archived package under its own namespace and no other code."""
    require(digest(path)==custodian.BASELINE,"Reference changed")
    prefix="Aislewatch-Tracking-014/Aislewatch-Flow/edge/"
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        pkg=Path(directory)/"_frozen014"
        pkg.mkdir()
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                leaf=n.removeprefix(prefix)
                if n.startswith(prefix) and Path(leaf).name==leaf and leaf.endswith((".py",".json")):
                    (pkg/leaf).write_bytes(z.read(n))
        require("_frozen014" not in sys.modules,"Another archived decoder is active")
        sys.path.insert(0,directory)
        try:
            ref=importlib.import_module("_frozen014.track_clips")
            require(Path(ref.__file__).resolve().parent==pkg.resolve() and ref.vision.FPS==5,
                    "Unexpected reference engine")
            yield ref
        finally:
            sys.path.remove(directory)
            for k in list(sys.modules):
                if k=="_frozen014" or k.startswith("_frozen014."):
                    del sys.modules[k]


def baseline(ref,file,zone):
    blocks=[]
    with closing(ref.vision._frames(str(file),False,Event())) as frames:
        offset=0
        while batch:=list(islice(frames,25)):
            # Retain all decoded frames. A tail shorter than the minimum one
            # second has no supported 0.14 decision and invalidates the run.
            require(len(batch)>=5,"Unsupported subsecond reference tail")
            tr=ref.item_tracks.Tracker(zone["shelves"],zone.get("basket"))
            for i,frame in enumerate(batch):
                tr.step(frame,i,[])
            require(not tr.interrupted,"Cut in reference recording")
            tracks=tr.finish()
            cue=ref.shelf_evidence.checks([tr],[tracks])[0]
            for row in tracks:
                row.pop("signature",None)
            blocks.append(dict(start_s=offset/5,end_s=(offset+len(batch))/5,
                               review=bool(tracks or cue),tracks=tracks,shelf_check=cue))
            offset+=len(batch)
    require(blocks,"No decoded reference frames")
    return blocks


def _validate(req,source_map):
    mapping=custodian.read(source_map)
    root=Path(source_map).resolve().parent
    require(set(req)=={"job","operator","mode","partition","protocol","code_sha256","inputs","assets"}
            and req["mode"]=="single" and req["partition"] in ("test","shadow")
            and req["code_sha256"]==custodian.code_hash(),"Request or app mismatch")
    require(set(mapping)=={"sources","assets"} and set(mapping["sources"])==set(req["inputs"])
            and req["inputs"] and set(mapping["assets"])==set(req["assets"])==
            {"weights","settings","thresholds","zones","hardware","baseline","inference_adapter"},
            "Expected only authorized inputs and asset paths")
    assets={k:local(root,n) for k,n in mapping["assets"].items()}
    sources={k:local(root,n) for k,n in mapping["sources"].items()}
    require(len(set(req["inputs"].values()))==len(sources),"Repeated video")
    require({k:digest(p) for k,p in assets.items()}==req["assets"] and
            {k:digest(p) for k,p in sources.items()}==req["inputs"],"Asset or footage changed")
    require(digest(pilot_features.MODEL)==req["assets"]["weights"] and
            digest(__file__)==req["assets"]["inference_adapter"] and
            custodian.read(assets["hardware"])==hardware(),"Unexpected local model, adapter or runtime")
    cfg=custodian.read(assets["settings"])
    thresholds=custodian.read(assets["thresholds"])
    zones=custodian.read(assets["zones"])
    require(set(cfg)=={"rate","width","learned","aggregate","pose"} and cfg.pop("pose") is False
            and all(type(cfg[k]) is bool for k in ("learned","aggregate"))
            and type(cfg["rate"]) is int and 5<=cfg["rate"]<=15 and cfg["width"] in (320,640,960)
            and set(thresholds)=={"minimum"} and number(thresholds["minimum"])
            and 0<=thresholds["minimum"]<=1,"Unsupported replay settings")
    require(set(zones)==set(sources) and all("shelves" in z and z.get("boundary") and
            set(z)<={"shelves","basket","boundary"} for z in zones.values()),"Require installation zones and boundary")
    return sources,assets,zones,dict(**cfg,**thresholds)


def run(request,source_map,output):
    """The detection process has no access to any trial timing, grouping or truth."""
    req=custodian.read(request)
    require(not Path(output).exists(),"Existing raw file")
    sources,assets,zones,cfg=_validate(req,source_map)
    records={}
    pilot_features.weights.cache_clear()
    with reference(assets["baseline"],Path(output).resolve().parent) as ref:
        for name,p in sorted(sources.items()):
            zone=zones[name]
            candidate=pilot.analyze(p,**zone,**cfg)
            blocks=baseline(ref,p,zone)
            require(not candidate["notifications"] and not candidate["pose"] and
                    abs(blocks[-1]["end_s"]-candidate["duration_s"])<=.35,"Clock or processing mismatch")
            records[name]=dict(candidate=candidate,blocks=blocks)
    # Verify the exact same bytes after decoding, before releasing any evidence.
    _validate(req,source_map)
    raw=dict(request=req,records=records)
    custodian._publish(output,raw)
    return digest(output)


def _track(v,track,events,start,end):
    """Map declared observations to original-frame anchor samples without interpolation."""
    inside=lambda t:start<=t<end
    points=[p for p in track["points"] if inside(p[0])]
    row=dict(track_id=track["track_id"],video_id=v,source_zone=track["source_zone"],
             points=points,destination="unresolved",gaps=track["gaps"],conflict=track["conflict"])
    def anchor(event):
        if not points:
            return None
        t=event["seconds"]
        p=min(points,key=lambda p:abs(p[0]-t))
        return p if abs(p[0]-t)<=1e-5 else None
    pickup=events[0]
    if anchor(pickup):
        row["separation"]=anchor(pickup)
    else:
        # No box at departure means no valid pickup evidence. Retain the emission.
        row["points"]=[]
    for e in events:
        k=e["kind"]
        if not inside(e["seconds"]):
            continue
        if k=="reopen":
            row["destination"]="unresolved"
            row.pop("release",None)
            row.pop("release_zone",None)
        if k in ("basket","cart","shelf"):
            target=e["destination"]
            row["destination"]=k if k!="shelf" else (
                "same_shelf" if target==row["source_zone"] else "other_shelf")
            row["release_zone"]=target
            release=anchor(e)
            if release and row["points"]:
                row["release"]=release
    return row


def _join_video(v,rec,windows):
    run=rec["candidate"]
    blocks=rec["blocks"]
    events=run["events"]
    tracks=vector(run["tracks"],"track_id")
    by_id={k:[] for k in tracks}
    for e in events:
        require(e["item_id"] in by_id and e["kind"] in
                ("pickup","shelf","basket","cart","reopen","review","unresolved"),"Unknown emission")
        by_id[e["item_id"]].append(e)
    for seq in by_id.values():
        require(seq and seq[0]["kind"]=="pickup" and sum(e["kind"]=="pickup" for e in seq)==1,
                "Incomplete item history")
    rows=[]
    prev=0
    for w in sorted(windows,key=lambda x:x["start_s"]):
        require(set(w)=={"trial_id","video_id","start_s","end_s"},"Do not pass truth or other metadata")
        a,b=w["start_s"],w["end_s"]
        require(number(a) and number(b) and prev<=a<b<=blocks[-1]["end_s"]+.11,
                "Invalid encounter bounds")
        rows.append(dict(trial_id=w["trial_id"],status="ok",review=False,tracks=[],alerts=[]))
        prev=b
    windows=sorted(windows,key=lambda x:x["start_s"])
    def owner(t):
        return next((i for i,w in enumerate(windows) if w["start_s"]<=t<w["end_s"]),None)
    for k,seq in by_id.items():
        idx=owner(seq[0]["seconds"])
        if idx is not None:
            w=windows[idx]
            rows[idx]["tracks"].append(_track(v,tracks[k],seq,w["start_s"],w["end_s"]))
            rows[idx]["review"]=True
    outside=[]
    for n,e in enumerate(events):
        if e["kind"]!="review":
            continue
        t=e["seconds"]
        idx=owner(t)
        k=e["item_id"]
        linked=idx is not None and idx==owner(by_id[k][0]["seconds"])
        alert=dict(decision_id=f"{v}.event.{n}",time_s=t,track_ids=[k] if linked else [],video_id=v)
        if idx is None:
            outside.append(alert)
        else:
            rows[idx]["alerts"].append(alert)
    comparisons=[dict(trial_id=r["trial_id"],status="ok",review=False) for r in rows]
    for b in blocks:
        # 0.14 gives one decision on completion of a fixed block.
        idx=owner(b["end_s"]-.2)
        if idx is not None and b["review"]:
            comparisons[idx]["review"]=True
    return rows,comparisons,outside


def join(raw_path,index_path,out,checksum):
    """Separate postprocessor. Read timing only after verifying the raw replay commitment."""
    require(not Path(out).exists() and digest(raw_path)==checksum,"Raw replay changed or output exists")
    raw=custodian.read(raw_path)
    req=raw["request"]
    index=custodian.read(index_path)
    require(set(index)=={"job","encounters"} and index["job"]==req["job"],"Wrong job or extra keys")
    windows=list(vector(index["encounters"],"trial_id").values())
    require(set(req["inputs"])==set(raw["records"])=={w["video_id"] for w in windows},
            "Unpaired video inventory")
    candidate=[]
    reference_rows=[]
    extra=[]
    for v,rec in raw["records"].items():
        c,b,x=_join_video(v,rec,[w for w in windows if w["video_id"]==v])
        candidate.extend(c)
        reference_rows.extend(b)
        extra.extend(x)
    common=dict(source_hashes=req["inputs"],complete_chronological_replay=True)
    packet=dict(job=req["job"],operator=req["operator"],raw_sha256=checksum,
                candidate=dict(**common,predictions=candidate,outside_alerts=extra),
                baseline=dict(**common,predictions=reference_rows))
    custodian._publish(out,packet)
    return digest(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("hardware")
    for verb,keys in (("run",("request","sources","raw")),("join",("raw","index","paired"))):
        command=sub.add_parser(verb)
        for k in keys:
            command.add_argument(k,type=Path)
        if verb=="join":
            command.add_argument("--digest",required=True)
    a=p.parse_args()
    if a.action=="hardware":
        print(json.dumps(hardware()))
    elif a.action=="run":
        print(run(a.request,a.sources,a.raw))
    else:
        print(join(a.raw,a.index,a.paired,a.digest))


if __name__=="__main__":
    main()
