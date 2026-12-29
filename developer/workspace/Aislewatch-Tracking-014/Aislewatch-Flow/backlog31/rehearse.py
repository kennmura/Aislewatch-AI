"""Generate a 1,002-row comparison. Only the test double sees synthetic rows."""
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

from .fixture import fixture,backlog,baseline_rows,NOW,SENSITIVE,add
from .reader import Reader


def main():
    baseline_only=sys.argv[1:]==["--baseline-only"]
    with closing(fixture()) as db:
        backlog(db)
        legacy=baseline_rows(db)
        assert len(legacy)==1000
        sql_pending=db.execute("SELECT count(*) FROM events WHERE status='pending'").fetchone()[0]
        sql_unplaced=db.execute("SELECT count(*) FROM journeys WHERE has_item=1 AND stage='removed'").fetchone()[0]
        assert (sql_pending,sql_unplaced)==(1,1)
        print("Generated retained rows 1002. Independent SQLite counts. Pending 1, unplaced 1.",flush=True)
        pages={}
        if not baseline_only:
            reader=Reader(db,wall=lambda:NOW)
            for tab in ("pending","unplaced","reviewed","all"):
                first=reader.read(tab,size=2)
                pages[tab]=[dict(cursor=None,body=first)]
            cursor=pages["reviewed"][0]["body"]["next"]
            add(db,1003,status="dismissed",age=0)
            db.commit()
            pages["reviewed"].append(dict(cursor=cursor,
                body=reader.read("reviewed",size=2,cursor=cursor)))
        body=json.dumps(dict(baseline=legacy,pages=pages))
        if SENSITIVE in body or db.execute("SELECT count(*) FROM users").fetchone()[0]:
            raise ValueError("Unexpected fixture data")
        args=["node",str(Path(__file__).with_name("panel_check.cjs"))]
        if baseline_only:
            args.append("--baseline-only")
        subprocess.run(args,input=body,text=True,timeout=15,check=True)
    print("In-memory generated comparison only. No service or account. NO-GO.")


if __name__=="__main__":
    main()
