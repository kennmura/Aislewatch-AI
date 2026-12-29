"""Controlled 5 Hz occlusion regression against the exact 0.13.0 tracker.

Run python -m tools.gap_challenge PATH_TO_013_ITEM_TRACKS_PY NEW_OUTPUT.
No store footage. Discard generated H.264 files after both evaluations.
"""
import argparse
import csv
import hashlib
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import cv2
import numpy as np
from edge import item_tracks, vision

OLD_SHA="9e7b3e68711a1cc4fc49c2a8b1f4c12deb299b6006bad6080b969c1d57473e94"
SHELVES={"Shelf 1":[.03,.1,.26,.4],"Shelf 2":[.68,.1,.29,.4]}
BASKET=[.33,.67,.34,.30]
START=[21/320,48/180,20/320,26/180]
TARGETS={"Shelf 1":(54,40),"Shelf 2":(249,48),"Basket":(150,135)}
CONTROLS={"held":3,"missing":4,"ambiguous":3,"too_long":5,
          "camera_cut":2,"preexisting_twin":4,"passing_basket":2}


def load_baseline(path):
    code=path.read_bytes()
    if hashlib.sha256(code).hexdigest()!=OLD_SHA:
        raise ValueError("Select the original, unmodified 0.13.0 item_tracks.py.")
    name="edge._tracker013"
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    # Run only the bytes verified above. Resolve relative imports under edge.
    exec(compile(code,str(path),"exec"),module.__dict__)
    return module


def cases():
    for route in TARGETS:
        for gap,scale in enumerate([1.,.86,1.16,.74,1.32]):
            yield route,gap,scale,route
    for name,gap in CONTROLS.items():
        yield name,gap,1.,"open"


def motion(a,b):
    steps=max(1,int(np.ceil(np.linalg.norm(np.subtract(a,b))/17)))
    return [tuple(round(x+(y-x)*j/steps) for x,y in zip(a,b))
            for j in range(1,steps+1)]


def footage(route,gap,scale):
    rng=np.random.default_rng(1234)
    back=rng.integers(34,63,(180,320,3),dtype=np.uint8)
    for x in range(8,303,21):
        back[15:37,x:x+16]=rng.integers(40,180,(1,1,3))
        back[21:25,x:x+16]=(165,148,121)
    for k,(x,y,w,h) in {**SHELVES,"Basket":BASKET}.items():
        cv2.rectangle(back,(round(x*320),round(y*180)),
                      (round((x+w)*320),round((y+h)*180)),(112,112,112))
    patch=np.full((26,20,3),(35,85,226),np.uint8)
    patch[3:10,2:18]=(215,230,240)
    patch[16:21,3:15]=(65,45,38)
    patch[:2,:]=(120,160,190)
    patch[5:9,4:14:3]=(35,45,55)
    patch[:,0]//=2
    scaled=cv2.resize(patch,None,fx=scale,fy=scale)
    def paint(frame,p,loc):
        x,y=loc
        h,w=p.shape[:2]
        frame[y:y+h,x:x+w]=p
    # Identical approach. Last three horizontal velocities are 18, 15 and 13 px.
    start=[(21,48)]*5+[(43,48),(65,48),(87,48),(105,48),(120,48),(133,48)]
    end=(133+13*(gap+1),48)
    stop=TARGETS.get(route,(252,48))
    if route=="held":
        stop=(169,88)
    after=[end]+motion(end,stop)+[stop]*6
    if route=="passing_basket":
        b=TARGETS["Basket"]
        after=[end]+motion(end,b)+[b]+motion(b,(170,87))+[(170,87)]*5
    for i,p in enumerate(start+[None]*gap+after):
        f=back.copy()
        if route=="preexisting_twin":
            paint(f,patch,(222,48))
        if i<len(start):
            paint(f,patch,p)
        elif p is None:
            # Fully occluded path. There is no item image in these samples.
            cv2.ellipse(f,(167,59),(57,28),7,0,360,(107,146,179),-1)
        elif route not in ("missing","preexisting_twin"):
            paint(f,scaled,p)
            if route=="ambiguous":
                paint(f,scaled,(p[0]-33,p[1]+6))
        if route=="camera_cut" and i>=len(start):
            f=cv2.convertScaleAbs(f,alpha=.82,beta=87)
        f=cv2.convertScaleAbs(f,alpha=1.-.02*(i%3),beta=i%6)
        big=cv2.resize(f,(640,360),interpolation=cv2.INTER_NEAREST)
        yield cv2.cvtColor(big,cv2.COLOR_BGR2YUV_I420).tobytes()


def measure(module,frames,seed):
    tracker=module.Tracker(SHELVES,BASKET,[START] if seed else None)
    for i,frame in enumerate(frames):
        tracker.step(frame,i)
    rows=tracker.finish()
    assert all(r["verified"] is False and r["review_required"] is True for r in rows)
    result="missing" if not rows else "multiple"
    if len(rows)==1:
        result=rows[0]["destination"] or "open"
    return result,len(rows),sum(r["state"]!="open" for r in rows)


def summarize(rows):
    lines=["# Short occlusion checks at five frames per second","",
           "These are generated engineering fixtures. They cannot estimate recognition accuracy in a store.","",
           "| Starting information | Expected behavior | Clips | 0.13.0 matched | New tracker matched |",
           "|---|---|---:|---:|---:|"]
    for mode in ("automatic","seeded"):
        for label,where in [("Unobstructed transfer",lambda r:r["gap"]==0),
                            ("Transfer after 1–4 missing samples",lambda r:r["gap"]>0 and r["expected"]!="open"),
                            ("Leave the path open",lambda r:r["expected"]=="open")]:
            selected=[r for r in rows if mode==r["mode"] and where(r)]
            a,b=[sum(r[k]==r["expected"] for r in selected) for k in ("previous","current")]
            lines.append(f"| {mode.title()} | {label} | {len(selected)} | {a} | {b} |")
    lines.extend(["","Each of 22 H.264 clips runs twice, once with shelf rectangles alone and once with an initial product box. Both trackers receive the same decoded frames. These repeated runs are paired checks on the same 22 scenarios.",
       "","For each destination, the gap lengths are 0, 1, 2, 3 and 4 missing samples. After the gap, the relative scale is 1, 0.86, 1.16, 0.74 and 1.32 respectively. Gap length and scale vary together. The seven open controls cover a carried item, disappearance, ambiguous duplicates, a five-sample loss, a camera cut, stationary similar stock and a brief basket crossing.",
       "","A match requires exactly one candidate and the expected final destination or a single unresolved proposal as appropriate. Missing and multiple candidates both fail this check. No observation counts as a verified placement. The CSV shows all cases, including false placements in the open controls.",
       "","Run from Aislewatch-Flow with Python, NumPy, OpenCV and FFmpeg. Supply the original 0.13.0 edge/item_tracks.py and a fresh folder.",
       "","~~~powershell","python -m tools.gap_challenge path/to/previous/item_tracks.py new-check","~~~",""])
    return "\n".join(lines)


def main(baseline,out):
    old=load_baseline(baseline)
    cv2.setNumThreads(1)
    rows=[]
    with TemporaryDirectory() as folder:
        for j,(name,gap,scale,target) in enumerate(cases()):
            file=Path(folder)/f"clip-{j}.mp4"
            vision._encode(list(footage(name,gap,scale)),file)
            frames=list(vision._frames(str(file),False,Event()))
            digest=hashlib.sha256(b"".join(frames)).hexdigest()
            for mode in ("automatic","seeded"):
                row=dict(case=name,gap=gap,scale=scale,mode=mode,expected=target)
                for key,m in (("previous",old),("current",item_tracks)):
                    label,n,k=measure(m,frames,mode=="seeded")
                    row.update({key:label,key+"_tracks":n,key+"_placements":k})
                row.update(frames=len(frames),decoded_sha256=digest)
                rows.append(row)
    out.mkdir(exist_ok=False,parents=True)
    with (out/"gap-challenge.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary=summarize(rows)
    (out/"Gap-Challenge.md").write_text(summary,encoding="utf8")
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.baseline,args.out)
