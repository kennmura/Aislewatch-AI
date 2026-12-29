"""Exercise the deployed video path, including FFmpeg export, in private temp dirs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import numpy as np
from edge import interaction_ml as ml, vision
from tools.lab_motion import fit, summarize
from tools.train_paths import mnnit


SHIFTS = ml.SHIFTS + ((-1,1),(1,-1),(1,1),(-1,-1))


def replay(c, *, updated=False):
    detector = ml.Review() if updated else ml.Review(original=True)
    records = []
    with TemporaryDirectory() as folder:
        def receive(event):
            for key in ["poster", "clip"]:
                if Path(event[key]).stat().st_size <= 0:
                    raise ValueError("Empty evidence")
            if (event["kind"]!="interaction_ml" or event.get("tag_id") is not None
                    or event["clip_start"]!=0 or event["features"] is not None
                    or event["duration"]!=(len(detector.tiles)+1)/vision.FPS):
                raise ValueError("Wrong clip range or event type")
            records.append(event["duration"])
        vision.run(str(c.path), False, [0,0,1,1], 50, Path(folder), Event(),
                   lambda _image: None, receive, lambda _status: None, cue_detector=detector)
    if len(records)!=int(detector.score>=0):
        raise ValueError("App did not reproduce the model decision")
    if updated:
        return np.stack([np.concatenate(r) for r in ml.views(detector.tiles, SHIFTS)]), detector.score, len(records)
    return detector.features(), detector.score, len(records)


def grouped(clips, rows, out):
    # Supplemental cross-validation. Prior model development used part of this set.
    fold = [min(4,(int(c.group.split("-")[1])-1)//18) for c in clips]
    scores = np.zeros(len(clips))
    for i in range(5):
        tr = [j for j,f in enumerate(fold) if i!=f]
        model = fit([rows[j][0] for j in tr], [clips[j].label for j in tr])
        for j,f in enumerate(fold):
            if f==i:
                scores[j] = ml.margin(rows[j][0], model)
    with (out/"grouped.csv").open("w", encoding="utf8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["recording","block","acted_concealment","cross_fitted_margin","review_cue"])
        for c,f,s in zip(clips,fold,scores):
            w.writerow([c.name,f+1,c.label,f"{s:.9f}",int(s>=0)])
    return summarize([c.label for c in clips], scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("comparison_csv", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=range(1,9))
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    clips = mnnit(args.lab)
    with args.comparison_csv.open(encoding="utf8") as f:
        expected = {r["recording"]:r for r in csv.DictReader(f)}
    if {c.name for c in clips if c.split=="test"}!=set(expected):
        raise ValueError("Mismatch in comparison IDs")
    args.out.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(replay, clips))
    for c,(_,s,event) in zip(clips,rows):
        if c.name in expected:
            if (abs(float(expected[c.name]["margin"])-s)>1e-5
                    or int(expected[c.name]["review_cue"])!=event):
                raise ValueError("App and batch scores differ for "+c.name)
    stats = dict(replayed=len(rows), comparison_agreements=len(expected),
                 exported_clips=sum(r[2] for r in rows),
                 supplemental_grouped_cv=grouped(clips,rows,args.out))
    (args.out/"replay.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf8")
    print(json.dumps(stats))


if __name__=="__main__":
    main()
