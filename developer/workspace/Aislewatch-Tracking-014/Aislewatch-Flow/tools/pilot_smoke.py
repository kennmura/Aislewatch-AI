"""Disposable import/SQLite integration timing. No camera or external service."""
import argparse, json, os, shutil, subprocess, tempfile
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np
import cv2
import psutil

from edge import pilot, pilot_replay, db, workers, vision, flow
from tools.pilot_validation import fixture

SHELF=[.05,.08,.27,.60]
BASKET=[.35,.70,.35,.29]
BOUNDARY=[.35,.08,.16,.5]


def movie(file, cut):
    cmd=[vision.ffmpeg(),"-nostdin","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","640x360",
         "-r","12","-i","pipe:0","-c:v","libx264","-threads","1","-pix_fmt","yuv420p",str(file)]
    frames=[(np.full_like(im,250) if cut and t>=.75 else im).tobytes() for t,im in fixture(31001,3)]
    assert len(frames)==36
    subprocess.run(cmd,input=b"".join(frames),check=True,timeout=20,env=vision._env())


def trial(store, clip, cut=False):
    sup=workers.Supervisor(store)
    cid=db.uid()
    upload=store.work/("upload-"+cid)
    shutil.copyfile(clip,upload)
    with store.open(True) as con:
        when=db.stamp()
        con.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,focus,live,
          enabled,status,created_at,updated_at,analysis)
          VALUES(?,?,?, ?,50,'all',0,1,'processing',?,?,'pilot_basket')""",
          (cid,"Fixture","",json.dumps(SHELF+BASKET),when,when))
        con.execute("INSERT INTO pilot_runs(camera_id,created_at,boundary) VALUES(?,?,?)",
                    (cid,when,json.dumps(BOUNDARY)))
        cam=dict(con.execute("SELECT * FROM cameras WHERE id=?",(cid,)).fetchone())
    step=pilot.Engine.step
    notice=pilot_replay.Replay.on_event
    seen=[]
    wall=[]
    cue=[]
    rss=[]
    times=[]
    process=psutil.Process()
    def timed(model,t,frame,**kw):
        seen.append(round(t*12))
        times.append(clock())
        step(model,t,frame,**kw)
        wall.append((clock()-times[-1])*1000)
        rss.append(process.memory_info().rss)
    def observed(self,event):
        start=clock()
        notice(self,event)
        if event["kind"]!="review":return
        # A fresh connection proves the clip and receipt are visible after commit.
        with store.open() as con:
            row=con.execute("""SELECT event_id FROM pilot_observations WHERE camera_id=? AND
                  result='local_inbox' ORDER BY seq DESC LIMIT 1""",(cid,)).fetchone()
        if not row:return
        if not all((store.media/(row[0]+ext)).stat().st_size>0 for ext in (".mp4",".jpg")):
            raise RuntimeError("Missing saved evidence")
        now=clock()
        cue.append(dict(source_s=event["seconds"],frame_to_disk_ms=1000*(now-times[-1]),
                        decision_to_disk_ms=1000*(now-start)))
    with patch.object(pilot.Engine,'step',timed),patch.object(pilot_replay.Replay,'on_event',observed), \
            patch.object(sup.phone,"wake") as wake,patch.object(sup.phone,"queue") as phone, \
            patch.object(sup.alerts,"emit") as alert:
        start=clock()
        sup._run(cam,upload,workers.Job())
        elapsed=clock()-start
        if wake.called or phone.called or alert.called:raise RuntimeError("Unexpected delivery attempt")
    if upload.exists():raise RuntimeError("Temporary import remained")
    with store.open() as con:
        status=con.execute("SELECT status FROM cameras WHERE id=?",(cid,)).fetchone()[0]
        run=dict(con.execute("SELECT * FROM pilot_runs WHERE camera_id=?",(cid,)).fetchone())
        events=[json.loads(r[0]) for r in con.execute(
            "SELECT original FROM pilot_observations WHERE camera_id=? ORDER BY seq",(cid,))]
    row=dict(status=status,finished=bool(run["finished"]),elapsed_s=elapsed,frame_count=len(seen),
             missing_frames=len(set(range(36))-set(seen)),duplicate_frames=len(seen)-len(set(seen)),
             events=[r["kind"] for r in events],review_receipts=cue,
             sampled_peak_python_rss_mib=max(rss,default=0)/2**20,delivery_attempts=0)
    if cut:
        if status!="error" or row["finished"] or cue:raise RuntimeError("Cut not isolated")
    else:
        if status!="complete" or not row["finished"] or seen!=list(range(36)) or len(cue)!=1:
            raise RuntimeError("Replay incomplete")
        reference=pilot.analyze(str(clip),{"Shelf 1":SHELF},BASKET,boundary=BOUNDARY)
        if events!=[pilot_replay.observation(r) for r in reference["events"]]:
            raise RuntimeError("Worker and direct analysis diverged")
        row.update(exact_parity=True,frames_per_second=len(seen)/elapsed)
    return row,wall


def run(root):
    cv2.setNumThreads(1)
    ok=root/'input.mp4'
    cut=root/'cut.mp4'
    movie(ok,False)
    movie(cut,True)
    store=db.Storage(root/'temporary_store')
    store.initialize()
    with store.open(True) as con:flow.migrate(con)
    results=[]
    durations=[]
    for _ in range(2):
        r,w=trial(store,ok)
        results.append(r)
        durations.extend(w)
    failure,_=trial(store,cut,True)
    r,w=trial(store,ok)
    results.append(r)
    durations.extend(w)
    deliveries=[m for row in results for m in row["review_receipts"]]
    p95=lambda x:float(np.percentile(x,95))
    return dict(scope="Engineering only. Repeated generated 3s fixture 31001/3 at 12 Hz, one worker.",
        operational_release=False,synthetic=True,psutil=psutil.__version__,
        frames_expected=108,frames_missing=sum(i["missing_frames"] for i in results),
        attempts=results,cut_challenge=failure,manual_fresh_import_after_cut=r["finished"],
        live_reconnect=None,screen_latency_ms=None,soak_hours=0,clips_missing=3-len(deliveries),
        decision_to_disk_p95_ms=p95([d["decision_to_disk_ms"] for d in deliveries]),
        frame_to_disk_p95_ms=p95([d["frame_to_disk_ms"] for d in deliveries]),
        engine_step_p95_ms=p95(durations),sampled_peak_python_rss_mib=max(i["sampled_peak_python_rss_mib"] for i in results))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path,nargs="?",default=Path("pilot_evidence/performance.json"))
    args=p.parse_args()
    if args.output.exists():raise SystemExit("Choose a new file")
    with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,AISLEWATCH_PHONE_ENABLED="0"):
        result=run(Path(td))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="attempts"},indent=2))
