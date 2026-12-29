"""Only generated records in memory and a pipe to a disposable browser process."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from contextlib import closing
import base64
import json
import os
import sys
import subprocess
from backlog31 import fixture as f,reader
from route31 import replay as r,clips as c,batch
from edge import vision as v
from anchor31.points import locate
from time import monotonic
from math import isfinite

HERE=Path(__file__).resolve().parent


def collect(home):
    # The real file branch runs without a listener or supervisor.
    file=c.create(home,"together")
    book=r.Notebook()
    try:
        v.run(str(file),False,c.AREAS,50,home/"evidence",Event(),lambda im:None,
              book.submit,lambda status:None,cue_detector=batch.Reader(c.AREAS))
        report=book.report()
        anchors=locate(file,report["notes"])
        clips={}
        entries={}
        for slot,(start,n,count) in enumerate(report["clips"],1):
            path=book.saved[slot][0]
            clips[slot]=base64.b64encode(path.read_bytes()).decode("ascii")
            for episode,action,zone,tick in book.db.execute(
                    "SELECT episode,action,zone,tick FROM notes WHERE clip=? ORDER BY seq",(slot,)):
                if not start<=tick<start+n:
                    raise ValueError("Event outside evidence")
                anchor=anchors.get((episode,action,zone,tick))
                entries.setdefault(episode,[]).append(dict(clip=slot,action=action,zone=zone,anchor=anchor,
                                                  offset=(tick-start)/v.FPS,duration=n/v.FPS))
        if len(clips)!=4 or [len(entries[n]) for n in (1,2)]!=[2,4]:
            raise ValueError("Unexpected generated data")
        return clips,entries
    finally:
        book.db.close()


class Session:
    def __init__(self,clips,entries,*,clock=monotonic):
        db=self.db=f.fixture()
        f.backlog(db)
        self.clips=clips.copy()
        self.clock=clock
        self.origin=clock()
        self.revoked=False
        self.serial=0
        self.selected=None
        self.entries=entries
        self.reader=reader.Reader(db,wall=self.now)
        self.ids={i:f.key(1100+i) for i in entries}
        for i in self.ids:
            f.add(db,1100+i,"item_track",age=600+i)
        db.commit()
        self.scopes={i:tuple(db.execute("SELECT sequence,creation FROM backlog_scope WHERE event=?",
                                     (key,)).fetchone()) for i,key in self.ids.items()}

    def now(self):
        return f.NOW+self.clock()-self.origin

    def revoke(self):
        self.revoked=True
        self.clips.clear()
        self.selected=None

    def close(self):
        self.revoke()
        self.db.close()

    def cards(self):
        counts=self.reader.read("pending",size=20)["counts"]
        values=[]
        days=self.db.execute("SELECT retention_days FROM settings WHERE singleton=1").fetchone()[0]
        for i,key in self.ids.items():
            seq,creation=self.scopes[i]
            now=self.now()
            row=self.db.execute(reader.BASE+"""SELECT e.status,e.revision FROM classified c
                  JOIN events e ON c.id=e.id WHERE c.id=:key AND c.principal=1
                  AND c.sequence=:seq AND c.created_at=:creation AND c.kind='item_track'""",
                  {"key":key,"seq":seq,"creation":creation,
                   "cutoff":reader.instant(now-86400*days),"now":reader.instant(now)}).fetchone()
            if row:
                values.append(dict(episode=i,status=row[0],revision=row[1],timeline=self.entries[i]))
        # All overlapping time windows share a recording. Lose the source as a
        # whole if any original scoped record can no longer be established.
        if len(values)!=len(self.ids):
            self.revoke()
        return dict(counts=counts,cards=[] if self.revoked else values)

    def handle(self,req):
        if type(req) is not dict or type(req.get("op")) is not str:
            return {"error":"unsupported"}
        op=req["op"]
        if op=="load" and set(req)=={"op"}:
            self.selected=None
            return self.cards()
        n=req.get("episode")
        if type(n) is not int or n not in self.ids:
            return {"error":"unknown"}
        visible={v["episode"]:v for v in self.cards()["cards"]}
        if n not in visible:
            return {"error":"unavailable"}
        row=visible[n]
        if op=="clip" and set(req)=={"op","episode","part","revision"}:
            self.selected=None
            i=req["part"]
            if type(i) is not int or not 0<=i<len(row["timeline"]):
                return {"error":"unknown"}
            if type(req["revision"]) is not int or req["revision"]!=row["revision"]:
                return {"error":"stale"}
            point=row["timeline"][i].get("anchor")
            localized=(type(point) is dict and set(point)=={"x","y"} and
                 all(type(x) in (float,int) and 0<x<1 and isfinite(x) for x in point.values()))
            video=self.clips.get(row["timeline"][i]["clip"])
            if not video:
                return {"error":"unavailable"}
            self.serial+=1
            self.selected=(n,row["revision"],self.serial,localized,self.clock()+60)
            return {"video":video,"view":self.serial,"localized":localized}
        if op in {"alive","review"}:
            if (type(req.get("view")) is not int or type(req.get("revision")) is not int or
                    not self.selected or self.selected[:3]!=(n,req["revision"],req["view"]) or
                    req["revision"]!=row["revision"] or self.clock()>=self.selected[4]):
                return {"error":"stale"}
        if op=="alive" and set(req)=={"op","episode","revision","view"}:
            return {"ok":True}
        if op=="review" and set(req)=={"op","episode","revision","status","view"}:
            if type(req["revision"]) is not int or req["status"] not in ("pending","dismissed","uncertain"):
                return {"error":"unsupported"}
            if req["status"]=="dismissed" and not self.selected[3]:
                return {"error":"unlocalized"}
            self.selected=None
            seq,creation=self.scopes[n]
            with self.db:
                cursor=self.db.execute("""UPDATE events SET status=?,revision=revision+1
                     WHERE id=? AND revision=? AND demo=0 AND kind='item_track'
                     AND created_at=? AND EXISTS(SELECT 1 FROM backlog_scope
                      WHERE event=events.id AND creation=events.created_at AND sequence=?)""",
                     (req["status"],self.ids[n],req["revision"],creation,seq))
                if cursor.rowcount!=1:
                    return {"error":"stale"}
            return self.cards()
        return {"error":"unsupported"}

    def drop_generated(self,n):
        with self.db:
            self.db.execute("DELETE FROM events WHERE id=?",(self.ids[n],))

    def check(self):
        if self.db.execute("SELECT count(*) FROM journeys WHERE payment_source IS NOT NULL OR closed_reason IS NOT NULL").fetchone()[0]:
            raise ValueError("Unexpected closure")
        if self.db.execute("SELECT count(*) FROM users").fetchone()[0]:
            raise ValueError("Unexpected account")


def run():
    if sys.argv[1:]:
        raise ValueError("Generated data only")
    c.cv.setNumThreads(1)
    env={k:v for k,v in os.environ.items() if k.upper() in {
        "SYSTEMROOT","SYSTEMDRIVE","PATH","TEMP","TMP","NODE_PATH","TEST_CHROMIUM","USERPROFILE",
        "APPDATA","LOCALAPPDATA","WINDIR","COMSPEC","PATHEXT","PROGRAMFILES"}}
    with TemporaryDirectory() as tmp:
        media,rows=collect(Path(tmp))
    print("Generated",len(media),"clips and",sum(map(len,rows.values())),"movement cues. No original files.",flush=True)
    with subprocess.Popen(["node",str(HERE/"browser.cjs")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
          encoding="utf8",env=env) as child:
        session=None
        try:
            for line in child.stdout:
                if len(line)>400:
                    raise ValueError("Bad request")
                req=json.loads(line)
                if req=={"op":"reset"}:
                    if session:
                        session.check()
                        session.close()
                    session=Session(media,rows)
                    out={"ok":True}
                elif req=={"op":"expire"}:
                    session.drop_generated(1)
                    out={"ok":True}
                elif req=={"op":"supersede"}:
                    with session.db:
                        session.db.execute("UPDATE events SET status='uncertain',revision=revision+1 WHERE id=?",
                                           (session.ids[2],))
                    out={"ok":True}
                elif req=={"op":"revoke"}:
                    session.revoke()
                    out={"ok":True}
                else:
                    out=session.handle(req)
                msg=json.dumps(out,allow_nan=False)
                if f.SENSITIVE in msg or len(msg)>2000000:
                    raise ValueError("Unexpected fields")
                child.stdin.write(msg+"\n")
                child.stdin.flush()
            if child.wait(timeout=10)!=0:
                raise ValueError("Browser rehearsal failed")
            session.check()
        finally:
            if session:
                session.close()
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


if __name__=="__main__":
    run()
