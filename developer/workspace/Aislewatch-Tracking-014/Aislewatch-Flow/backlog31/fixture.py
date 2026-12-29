"""Synthetic SQLite data only, no service startup or account provisioning."""
import ast
from hashlib import sha256
from pathlib import Path
import sqlite3

from edge import flow,journey
from .reader import instant

APP=Path(__file__).resolve().parents[1]
NOW=1767225600
SENSITIVE="private-fixture-do-not-display"
PINS={
    "edge/app.py":"8E67D2330D90A6089CFCE830BBD5A24216BA8FEF7FD0165209D1273BCD076059",
    "edge/db.py":"FDE01D86DC05E4FAB2FF670DBF2204C712EB981CDC219C4C23B515D2E18F7303",
    "edge/flow.py":"16F017152FFBCF3CE039CC143674C8766D3A6C376A83AD5EA4E08A33B51263E7",
    "edge/journey.py":"4485AB42C8562902B4E8B5A1477ACAC3A9473E9B17203049F0DF2DC13A18F229",
    "web/inbox.js":"42D7D6C2B5BAF090A294D662CB63B6B5CF9D07B159812361690D38BB2AD18B98",
    "web/main.js":"FDFB3241A95F1A5B383823410C0DB20D97169E89EE83114F4C806EC9608A8CA1",
}


def source(name):
    body=(APP/name).read_bytes()
    if sha256(body).hexdigest().upper()!=PINS[name]:
        raise ValueError("Changed baseline")
    return body.decode("utf8")


def fixture():
    # Take only the existing schema string. Do not initialize Storage, files or services.
    for name in PINS:
        source(name)
    tree=ast.parse(source("edge/db.py"))
    ddl,=[node.args[0].value for node in ast.walk(tree) if isinstance(node,ast.Call)
          and isinstance(node.func,ast.Attribute) and node.func.attr=="executescript"]
    db=sqlite3.connect(":memory:")
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(ddl)
    flow.migrate(db)
    db.execute("""CREATE TABLE backlog_scope(sequence INTEGER PRIMARY KEY AUTOINCREMENT,
               event TEXT UNIQUE NOT NULL REFERENCES events(id) ON DELETE CASCADE,creation TEXT NOT NULL)""")
    db.commit()
    return db


def key(i):
    return f"{i:032x}"


def include(db,i):
    db.execute("""INSERT INTO backlog_scope(event,creation)
                  SELECT id,created_at FROM events WHERE id=?""",(key(i),))


def add(db,i,kind="zone_activity",status="pending",age=60,*,in_scope=True,demo=0):
    when=instant(NOW-age)
    db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,duration,offset,
                  demo,status,notes,reviewer,features,priority) VALUES(?,?,?,?,?,?,2,1,?,?,?,?,?,.75)""",
               (key(i),SENSITIVE,SENSITIVE,kind,SENSITIVE,when,demo,status,SENSITIVE,SENSITIVE,SENSITIVE))
    journey.start(db,key(i),kind,False,when)
    if in_scope:
        include(db,i)


def backlog(db):
    # A single inert, completed import keeps the original "new store" branch out.
    db.execute("""INSERT INTO cameras(id,name,location,uri,zone,sensitivity,focus,live,
                  enabled,status,created_at,updated_at) VALUES(?,?,?,NULL,'[0,0,1,1]',50,'all',
                  0,0,'complete',?,?)""",(SENSITIVE,SENSITIVE,SENSITIVE,instant(NOW-4000),instant(NOW)))
    add(db,1,age=3600)
    add(db,2,"item_removed","dismissed",age=3500)
    for i in range(3,1003):
        add(db,i,status="dismissed")
    db.commit()


def baseline_rows(db):
    # Extract the original f-string's literal SQL and single trusted substitution.
    # No import of edge.app and no evaluation of request, authentication or delivery code.
    tree=ast.parse(source("edge/app.py"))
    query,=[n for n in ast.walk(tree) if isinstance(n,ast.JoinedStr) and
            "LIMIT 1000" in ast.get_source_segment(source("edge/app.py"),n)]
    pieces=[]
    for value in query.values:
        if isinstance(value,ast.Constant):
            pieces.append(value.value)
        elif isinstance(value,ast.FormattedValue) and ast.unparse(value.value)=="journey.DISPOSITION_SQL":
            pieces.append(journey.DISPOSITION_SQL)
        else:
            raise ValueError("Unexpected baseline query")
    # The comparison can only see generated, in-scope metadata.
    if db.execute("SELECT count(*) FROM events").fetchone()[0]!=db.execute(
            "SELECT count(*) FROM backlog_scope").fetchone()[0]:
        raise ValueError("Original reader restricted to fully scoped fixtures")
    keys="id status demo linked_to unit_root disposition stage kind".split()
    return [{k:row[k] for k in keys} for row in db.execute("".join(pieces))]
