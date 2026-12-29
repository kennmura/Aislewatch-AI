"""Review one to four synchronized local recordings without saving any frames.

Run python -m edge.track_clips cameras.json fresh-results [--pose].
Calibrate rectangles in normalized xywh on each 16:9 letterboxed picture.
Files are relative to the JSON file. In every view, use identical names for
the same physical shelves and designate the same fixed basket, if visible.
"""
import argparse
from contextlib import ExitStack, closing
import csv
import json
import os
from pathlib import Path
import threading

from . import item_fusion, item_tracks, shelf_evidence, vision


def _local(value, base=None):
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value,str) or not value.strip() or not value.isprintable():
        raise ValueError("Choose a local path.")
    drive, rest = os.path.splitdrive(value)
    if (value.replace("\\","/").startswith("//") or ":" in rest or
            (drive and (len(drive)!=2 or not os.path.isabs(value)))):
        raise ValueError("URLs, shared paths and drive-relative paths are unavailable.")
    path = (base or Path.cwd())/value
    if os.name=="nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor)==4:
            raise ValueError("Choose a local drive.")
    path = path.resolve()
    if path.as_posix().startswith("//"):
        raise ValueError("Choose a local path.")
    return path


def _mapping(pairs):
    obj = dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("Duplicate configuration fields or shelf names.")
    return obj


def _ticks(value, minimum, maximum):
    if type(value) in (int,float) and minimum<=value<=maximum:
        steps = value*vision.FPS
        if abs(steps-round(steps))<1e-8:
            return round(steps)
    raise ValueError(f"Use seconds from {minimum} to {maximum} in 0.2 second steps.")


def _box(values):
    if (not isinstance(values,list) or len(values)!=4 or
            any(type(v) not in (int,float) or not 0<=v<=1 for v in values)):
        raise ValueError("Each rectangle needs four normalized numbers.")
    # Tracker checks bounds, minimum dimensions and disjoint areas.
    return values


def _load(config):
    path = _local(config)
    if not path.is_file():
        raise ValueError("Choose a local JSON configuration file.")
    with path.open("rb") as f:
        data = f.read(65537)
    if len(data)>65536:
        raise ValueError("Configuration exceeds 64 KiB.")
    cfg = json.loads(data.decode("utf-8-sig"),object_pairs_hook=_mapping)
    if not isinstance(cfg,dict) or set(cfg)-{"synchronized","views","duration_s"}:
        raise ValueError("Use views, synchronized and duration_s in the configuration.")
    views = cfg.get("views")
    if not isinstance(views,list) or not 1<=len(views)<=4:
        raise ValueError("Supply one to four local recordings.")
    if len(views)>1 and cfg.get("synchronized") is not True:
        raise ValueError("Confirm the recordings show the same time and set synchronized to true.")
    limit = _ticks(cfg.get("duration_s",24),1,item_tracks.MAX_FRAMES//vision.FPS)
    cameras = []
    for view in views:
        if not isinstance(view,dict) or set(view)-{"file","shelves","basket","products","offset_s","duration_s"}:
            raise ValueError("Check the view configuration fields.")
        if "duration_s" in view:
            limit = min(limit,_ticks(view["duration_s"],1,item_tracks.MAX_FRAMES//vision.FPS))
        video = _local(view.get("file"),path.parent)
        if not video.is_file() or any(video.samefile(p) for p,_,_ in cameras):
            raise ValueError("Choose a distinct local video file per camera.")
        offset = _ticks(view.get("offset_s",0),0,60)
        shelves = view.get("shelves")
        if (not isinstance(shelves,dict) or
                any(k!=k.strip() or not k.isprintable() for k in shelves)):
            raise ValueError("Supply a mapping of physical shelf names to rectangles.")
        basket,products = view.get("basket"),view.get("products",[])
        if not isinstance(products,list) or len(products)>item_tracks.MAX_TRACKS:
            raise ValueError("Supply a list of up to twelve initial product rectangles.")
        tracker = item_tracks.Tracker({k:_box(v) for k,v in shelves.items()},
                                      _box(basket) if basket is not None else None,
                                      [_box(r) for r in products])
        cameras.append((video,offset,tracker))
    return cameras,limit


def _models():
    try:
        from .behavior import Models
        return Models()
    except (ImportError,OSError,RuntimeError,ValueError,AttributeError):
        raise vision.VisionError("Check the optional local pose installation or omit --pose.") from None


def _analyse(cameras,limit,pose):
    stop = threading.Event()
    with ExitStack() as stack:
        models = stack.enter_context(closing(_models())) if pose else None
        streams = []
        for video,offset,_ in cameras:
            stream = stack.enter_context(closing(vision._frames(str(video),False,stop)))
            for _ in range(offset):
                if next(stream,None) is None:
                    raise ValueError("An offset runs past the end of its recording.")
            streams.append(stream)
        # zip stops at the shortest view. Only complete, aligned steps reach trackers.
        count = 0
        for index,*frames in zip(range(limit),*streams):
            for (_,_,tracker),frame in zip(cameras,frames):
                hands = []
                if models is not None:
                    poses,_ = models.observe(frame)
                    hands = [(p[0]*vision.H/vision.W,p[1]) for pose_row in poses
                             for p in pose_row[-1] if p is not None]
                tracker.step(frame,index,hands)
            count += 1
    if count<vision.FPS:
        raise ValueError("At least one second of aligned footage is required.")
    views = [dict(index=i,offset_s=offset/vision.FPS,interrupted=t.interrupted,
                  tracks=t.finish(),shelf_check=None) for i,(_,offset,t) in enumerate(cameras)]
    suggestions = item_fusion.fuse([v["tracks"] for v in views])
    weak = shelf_evidence.checks([t for _,_,t in cameras],[v["tracks"] for v in views])
    for view,cue in zip(views,weak):
        view["shelf_check"] = cue
        for track in view["tracks"]:
            track.pop("signature",None)
    return dict(fps=vision.FPS,duration_s=count/vision.FPS,limit_s=limit/vision.FPS,
                pose=pose,review_required=True,verified=False,views=views,
                suggestions=suggestions)


def _cell(value):
    if isinstance(value,str) and value.lstrip().startswith(("=","+","-","@","＝","＋","－","＠")):
        return "'"+value
    return value


def run(config, output, pose=False):
    """Analyse a JSON configuration and create a fresh local results directory."""
    out = _local(output)
    if out.exists():
        raise ValueError("Choose a new output directory.")
    cameras,limit = _load(config)
    report = _analyse(cameras,limit,pose)
    encoded = json.dumps(report,allow_nan=False,indent=2)+"\n"
    out.mkdir(mode=0o700,exist_ok=False)
    with (out/"tracks.json").open("x",encoding="utf8") as f:
        f.write(encoded)
    with (out/"summary.csv").open("x",encoding="utf-8-sig",newline="") as f:
        fields = ["source","start","end","state","destination","support","members",
                  "review_required","verified","reason"]
        writer = csv.DictWriter(f,fieldnames=fields,quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in report["suggestions"]:
            record = {k:_cell(row[k]) for k in fields}
            record["members"] = " | ".join(f"view {v+1} track {i}" for v,i in row["members"])
            writer.writerow(record)
    return report


def run_pilot(config,output,stop=None):
    """Use the same local decoder and thresholds as the import worker."""
    from .pilot import analyze
    path=_local(config)
    if path.stat().st_size>65536:raise ValueError("Configuration too large")
    cfg=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=_mapping)
    if set(cfg)!={"views"} or len(cfg['views'])!=1:raise ValueError('One continuous local camera is supported')
    v=cfg['views'][0]
    if not isinstance(v,dict) or not {'shelves','file'}<=set(v) or set(v)-{'shelves','file','boundary','basket','equipment'}:
        raise ValueError("Specify a camera file, shelves, optional boundary and basket or equipment")
    dst=_local(output)
    if dst.exists():raise ValueError("Choose a new output directory")
    r=analyze(_local(v['file'],path.parent),v['shelves'],v.get('basket'),boundary=v.get('boundary'),
              approved=v.get('equipment'),stop=stop,max_seconds=vision.FILE_SECONDS)
    dst.mkdir(exist_ok=False)
    (dst/'tracks.json').write_text(json.dumps(r,allow_nan=False,indent=2),encoding='utf-8')
    with (dst/'summary.csv').open("x",encoding="utf-8-sig",newline="") as f:
        fields=['seconds','item_id','kind','source','destination','reason','verified']
        writer=csv.DictWriter(f,fieldnames=fields,quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in r['events']:writer.writerow({k:_cell(row[k]) for k in fields})
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",help="JSON configuration with calibrated views")
    p.add_argument("output",help="New results directory under an existing local folder")
    p.add_argument("--pose",action="store_true",help="Use installed local wrist models")
    g=p.add_mutually_exclusive_group()
    g.add_argument('--pilot',action='store_true',help='Experimental one-camera replay. No notifications.')
    g.add_argument('--legacy-014',action='store_true',help='Historical short-clip analysis (default).')
    args = p.parse_args()
    try:
        if args.pilot:
            if args.pose:p.error('Pose is disabled for the pilot')
            result=run_pilot(args.config,args.output)
            print(f"{len(result['events'])} observations. Experimental replay only. Verify each item manually.")
            return
        result = run(args.config,args.output,args.pose)
    except (ValueError,vision.VisionError) as exc:
        p.error(str(exc))
    except (OSError,RuntimeError,RecursionError):
        p.error("Check local file permissions, the configuration and FFmpeg.")
    except ImportError:
        p.error("Install the local OpenCV review dependencies.")
    count = len(result["suggestions"])
    label = "suggestion" if count==1 else "suggestions"
    print(f'{result["duration_s"]:.1f}s analysed. {count} pickup {label}. '
          'Check tracks.json and summary.csv. All placements require review.')
    for i,view in enumerate(result["views"]):
        if view["shelf_check"]:
            print(f'View {i+1}. {view["shelf_check"]["reason"]}')
    if any(v["interrupted"] for v in result["views"]):
        print("View change detected. Check camera alignment and use one fixed shot per recording.")


if __name__=="__main__":
    main()
