"""Generated-only source adapter and in-memory evidence replacement exercise."""
from collections import deque
from types import FunctionType
from edge import vision as v
from route31 import clips as c


class Context:
    def __init__(self):
        self.used=False
        self.high=0
        self.status=[]

    def __call__(self,book,home,detector,stop):
        if self.used or book.saved or not callable(getattr(book,"generated_source",None)):
            raise ValueError("Use one fresh generated notebook")
        self.used=True
        db=book.db
        if db.execute("PRAGMA database_list").fetchone()[2] or any(home.iterdir()):
            raise ValueError("Temporary empty fixture required")
        db.execute("""CREATE TABLE range31(
            clip INTEGER PRIMARY KEY REFERENCES footage(id) ON DELETE CASCADE,
            low INTEGER NOT NULL,high INTEGER NOT NULL,active TEXT UNIQUE NOT NULL,
            outcome TEXT NOT NULL DEFAULT 'pending')""")
        count=0
        history=deque(maxlen=v.HISTORY)
        pending={}
        read_error=None

        def emit(event):
            ticks=[r["tick"] for r in event["observations"]]
            lo=max(0,min(ticks)-v.EVIDENCE_BEFORE)
            hi=max(ticks)+v.EVIDENCE_AFTER
            if hi-lo>v.HISTORY or min(ticks)!=round(event["offset"]*v.FPS):
                raise v.VisionError("Unsupported evidence span")
            if event["clip"].parent!=home:
                raise ValueError("Unexpected output")
            # The unmodified writer can publish its last pending cue during EOF
            # without offering an extension. Take ownership for every initial clip.
            book.submit(dict(event,extending=True))
            key,first,n=db.execute("SELECT id,first,n FROM footage WHERE decision=?",
                                   (event["decision_tick"],)).fetchone()
            with db:
                db.execute("INSERT INTO range31(clip,low,high,active) VALUES(?,?,?,?)",
                           (key,lo,hi,book.saved[key][0].name))
            pending[key]=(lo,hi,first,n)
            # No callback to the native pending queue. Exactly one owner of extensions.
            return None

        def save_more(key,lo,end,seq):
            previous,poster=book.saved[key]
            staged=home/("upgrade-"+str(key)+".mp4")
            committed=False

            def update(changes):
                nonlocal committed
                start,n,path=book.check_file(changes)
                if stop.is_set():
                    return
                if (start!=lo or n!=end-lo or path.parent!=home or staged.exists()
                        or path==previous or previous.parent!=home):
                    raise ValueError("Replacement mismatch")
                # Do not overwrite the saved clip. Select the new sibling and its
                # frame range in a single SQLite transaction. Keep the old bytes on failure.
                path.rename(staged)
                try:
                    with book.during_extension(),db:
                        if stop.is_set():
                            raise ValueError("Cancelled")
                        a=db.execute("""UPDATE footage SET first=?,n=?,growing=0
                                      WHERE id=? AND growing=1 AND first>=? AND first+n<=?""",
                                     (lo,n,key,lo,end))
                        b=db.execute("UPDATE range31 SET active=? WHERE clip=? AND active=?",
                                     (staged.name,key,previous.name))
                        if a.rowcount!=1 or b.rowcount!=1:
                            raise ValueError("Stale callback")
                except BaseException:
                    staged.unlink(missing_ok=True)
                    raise
                book.saved[key]=(staged,poster)
                committed=True
                previous.unlink(missing_ok=True)

            if not stop.is_set():
                v._extend(seq,lo,home,update,stop)
            return committed

        def drain(final=False):
            for key,(lo,hi,first,n) in tuple(pending.items()):
                if not final and count<hi:
                    continue
                end=min(hi,count)
                if stop.is_set():
                    result="short_cancelled"
                elif count-len(history)>lo or end<first+n or lo>first:
                    result="short_unknown"
                else:
                    ok=(lo==first and end==first+n)
                    if not ok:
                        base=count-len(history)
                        seq=list(history)[lo-base:end-base]
                        ok=len(seq)==end-lo and save_more(key,lo,end,seq)
                    if stop.is_set():
                        result="short_cancelled"
                    elif not ok:
                        result="short_write"
                    elif end==hi:
                        result="window_complete"
                    else:
                        result="short_read" if read_error is not None else "short_eof"
                with db:
                    db.execute("UPDATE footage SET growing=0 WHERE id=?",(key,))
                    db.execute("UPDATE range31 SET outcome=? WHERE clip=?",(result,key))
                del pending[key]

        def frames(source,live,cancel):
            nonlocal count,read_error
            if source!="inert" or live is not True or cancel is not stop:
                raise ValueError("Generated input only")
            feed=book.generated_source(source,live,cancel)
            try:
                while not stop.is_set():
                    try:
                        raw=next(feed)
                    except StopIteration:
                        return
                    except v.VisionError as exc:
                        # Permit native EOF flushing, then re-raise the original read error.
                        read_error=exc
                        return
                    if type(raw) is not bytes or len(raw)!=v.NBYTES or count>=60*v.FPS:
                        raise v.VisionError("Generated input out of bounds")
                    if stop.is_set():
                        return
                    history.append(raw)
                    count+=1
                    self.high=max(self.high,len(history))
                    yield raw
                    drain()
            finally:
                feed.close()

        run=FunctionType(v.run.__code__,vars(v)|{"_frames":frames},v.run.__name__,v.run.__defaults__,v.run.__closure__)
        try:
            run("inert",True,c.AREAS,50,home,stop,lambda frame:None,emit,lambda state:None,
                cue_detector=detector)
            drain(final=True)
            for key,active,status in db.execute("SELECT clip,active,outcome FROM range31 ORDER BY clip"):
                if status=="pending" or book.saved[key][0].name!=active:
                    raise RuntimeError("Unbound generated media")
                self.status.append(status)
            if read_error is not None:
                raise read_error
        finally:
            pending.clear()
            history.clear()
