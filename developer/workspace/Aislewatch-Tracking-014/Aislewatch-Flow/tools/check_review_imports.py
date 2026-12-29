"""Verify two private, disposable import copies against the labeled H.264 edition."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from edge import flow, journey, workers, vision
from edge.db import Storage, stamp, uid


def check(root):
    with TemporaryDirectory() as folder:
        store = Storage(folder)
        store.initialize()
        supervisor = workers.Supervisor(store)
        for label,expected in [("normal",0),("shoplifting",1)]:
            source = root/label/(label+"-46.mp4")
            upload = Path(folder)/("upload-"+uid())
            shutil.copyfile(source,upload)
            key = uid()
            with store.open(True) as db:
                flow.migrate(db)
                db.execute("""INSERT INTO cameras(id,name,location,zone,sensitivity,live,enabled,status,
                              created_at,updated_at,analysis) VALUES(?,?,'','[0,0,1,1]',50,0,1,'processing',
                              ?,?,'interaction_ml')""",(key,"trial",stamp(),stamp()))
                row = db.execute("SELECT * FROM cameras WHERE id=?",(key,)).fetchone()
            with patch.object(supervisor.phone,"queue") as phone, patch.object(supervisor.alerts,"emit") as alerts:
                supervisor._run(row,upload,workers.Job())
                phone.assert_not_called()
                assert alerts.call_count==expected
                if expected:
                    assert alerts.call_args.args[0]["quiet"]
            assert not upload.exists() and source.is_file()
            with store.open(True) as db:
                assert db.execute("SELECT status FROM cameras WHERE id=?",(key,)).fetchone()[0]=="complete"
                events = db.execute("SELECT * FROM events WHERE camera_id=?",(key,)).fetchall()
                assert len(events)==expected
                if not expected:
                    continue
                e = events[0]
                assert e["kind"]=="interaction_ml" and e["clip_start"]==0
                assert (store.media/(e["id"]+".mp4")).is_file()
                case = flow.details(db,e["id"])
                assert not case["has_item"] and case["disposition"] is None
                case = journey.change(db,e["id"],"removed","reviewer",case["revision"])
                assert case["disposition"]=="pending"
                case = journey.change(db,e["id"],"basket","reviewer",case["revision"])
                assert case["stage"]!="closed" and case["disposition"]=="basket"
                case = journey.change(db,e["id"],"returned","reviewer",case["revision"])
                assert case["stage"]=="closed" and case["disposition"]=="shelf"
    print("Two disposable camera jobs passed, including a simulated staff review. No phone deliveries.")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab",type=Path)
    args=p.parse_args()
    check(args.lab)
