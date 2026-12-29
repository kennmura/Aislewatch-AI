"""Retry brief sharing conflicts without holding the camera or SQLite lock."""
from pathlib import Path
import time
import shutil
import os
import re

def recover(store):
    # Called only at startup under the process lock. A committed replacement
    # has evidence=saved. If commit was interrupted restore the short clip.
    for backup in store.media.glob('*.previous'):
        key=backup.stem
        if not re.fullmatch('[a-f0-9]{1,32}',key) or backup.is_symlink():
            raise RuntimeError('Unexpected clip recovery file')
        with store.open(True) as db:
            row=db.execute('SELECT evidence FROM events WHERE id=?',(key,)).fetchone()
            if row and row[0]!='saved':
                backup.replace(store.media/(key+'.mp4'))
                db.execute("UPDATE events SET evidence='short' WHERE id=?",(key,))
            else:backup.unlink()

def extend(store,lock,key,new):
    for delay in (0,.05,.1,.2,.35,.5,.7):
        if delay:time.sleep(delay)
        old=store.media/(key+'.mp4')
        backup=store.media/(key+'.previous')
        with lock:
            if backup.exists():return False
            changed=False
            try:
                with store.open(True) as db:
                    if not db.execute("SELECT 1 FROM events WHERE id=?",(key,)).fetchone():return False
                    try:
                        tmp=Path(new['clip']).with_suffix('.backup')
                        try:
                            shutil.copyfile(old,tmp)
                            os.replace(tmp,backup)
                        finally:tmp.unlink(missing_ok=True)
                        Path(new['clip']).replace(old)
                    except PermissionError:
                        backup.unlink(missing_ok=True)
                        continue
                    changed=True
                    db.execute("UPDATE events SET clip_start=?,duration=?,evidence='saved' WHERE id=?",
                               (new["clip_start"],new["duration"],key))
            except BaseException:
                if changed:backup.replace(old)
                else:backup.unlink(missing_ok=True)
                raise
            backup.unlink()
            return True
    with lock,store.open(True) as db:
        db.execute("UPDATE events SET evidence='short' WHERE id=? AND evidence='extending'",(key,))
    return False
