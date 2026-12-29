"""Read-only backlog experiment, restricted to generated memory fixtures."""
from collections import OrderedDict
from datetime import datetime,timezone
from hashlib import sha256
import re
import secrets
import sqlite3
import time

from edge.journey import DISPOSITION_SQL


MAX_PAGE=100
MAX_CURSORS=16
LIFETIME=120
TABS={"all":"1","pending":"status='pending'","reviewed":"status<>'pending'","unplaced":"unplaced=1"}

# Only the generated review scope is visible. No video, feature, location,
# notes, identities, camera details, ranking scores or product identifiers.
BASE=f"""WITH eligible AS (
  SELECT e.id,e.created_at,e.status,e.kind,j.stage,b.sequence,
    {DISPOSITION_SQL},
    NOT EXISTS(SELECT 1 FROM journey_links WHERE other_id=e.id)
    AND NOT EXISTS(SELECT 1 FROM unit_sightings WHERE event_id=e.id AND primary_id<>e.id) AS principal
  FROM events e
  JOIN backlog_scope b ON b.event=e.id AND b.creation=e.created_at
  LEFT JOIN journeys j ON j.event_id=e.id
  WHERE e.demo=0 AND e.created_at>=:cutoff AND e.created_at<=:now
), classified AS (
  SELECT *, CASE WHEN principal AND
    (disposition='pending' OR
      (kind IN ('pilot_review','item_track') AND disposition IS NULL
       AND (stage IS NULL OR stage<>'closed') AND status<>'dismissed'))
    THEN 1 ELSE 0 END AS unplaced
  FROM eligible
)
"""
SUMMARY=BASE+"""SELECT COUNT(*),COUNT(*) FILTER (WHERE status='pending'),
   COUNT(*) FILTER (WHERE status<>'pending'),COUNT(*) FILTER (WHERE unplaced=1),
   backlog_revision(sequence,id,created_at,status,unplaced)
   FROM classified"""


class _Revision:
    """Compare visible projections even when two corrections cancel in the counts.

    Kept in memory. No change hint for independent writes outside the scope.
    This is a refresh hint, never an authorization or evidence mechanism.
    """
    def __init__(self):
        self.value=0

    def step(self,*row):
        self.value ^= int.from_bytes(sha256(repr(row).encode()).digest(),"big")

    def finalize(self):
        return self.value.to_bytes(32,"big")


class RefreshRequired(ValueError):
    """A missing, consumed, expired or mismatched cursor cannot silently restart a list."""


def instant(seconds):
    return datetime.fromtimestamp(seconds,timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")


class Reader:
    def __init__(self,db,*,wall=time.time,monotonic=time.monotonic):
        if (not isinstance(db,sqlite3.Connection)
            or any(row[2] for row in db.execute("PRAGMA database_list"))
            or db.execute("PRAGMA foreign_keys").fetchone()[0]!=1
            or db.execute("PRAGMA temp_store").fetchone()[0]!=2):
            raise ValueError("Requires a generated memory database")
        self.db=db
        db.create_aggregate("backlog_revision",5,_Revision)
        self.wall=wall
        self.monotonic=monotonic
        self._pages=OrderedDict()

    def read(self,tab,*,size=25,cursor=None):
        if type(tab) is not str or tab not in TABS or type(size) is not int or not 1<=size<=MAX_PAGE:
            raise ValueError("Invalid queue or page size")
        if self.db.in_transaction:
            raise ValueError("Commit generated changes before reading")
        current=self.monotonic()
        for token,item in list(self._pages.items()):
            if item[0]<=current:
                del self._pages[token]
        prior=None
        if cursor is not None:
            if (type(cursor) is not str or len(cursor)!=32 or cursor not in self._pages
                or self._pages[cursor][1:3]!=(tab,size)):
                raise RefreshRequired("Refresh this queue")
            prior=self._pages.pop(cursor)
        self.db.execute("BEGIN")
        try:
            days=self.db.execute("SELECT retention_days FROM settings WHERE singleton=1").fetchone()[0]
            if type(days) is not int or not 1<=days<=90:
                raise ValueError("Invalid retention")
            now=self.wall()
            params={"cutoff":instant(now-days*86400),"now":instant(now),"limit":size+1}
            summary=self.db.execute(SUMMARY,params).fetchone()
            counts=dict(zip(TABS,summary[:4],strict=True))
            revision=summary[4]
            if prior is None:
                bound=self.db.execute("SELECT COALESCE(MAX(sequence),0) FROM backlog_scope").fetchone()[0]
                initial=revision
                expiry=current+LIFETIME
                predicate=""
            else:
                expiry,_,_,bound,initial,created,key=prior
                predicate="AND (created_at,id)<(:created,:key)"
                params.update(created=created,key=key)
            params["bound"]=bound
            # Both the tab and seek predicate are internal constants. The caller
            # supplies no SQL. A removed marker row is not needed to continue.
            rows=self.db.execute(BASE+f"""SELECT id,created_at,status,unplaced FROM classified
                 WHERE sequence<=:bound AND {TABS[tab]} {predicate}
                 ORDER BY created_at DESC,id DESC LIMIT :limit""",params).fetchall()
            listed=[]
            for key,_,status,flag in rows[:size]:
                if (not re.fullmatch("[0-9a-f]{32}",key) or
                    status not in {"pending","flagged","dismissed","uncertain"}):
                    raise ValueError("Invalid generated row")
                listed.append(dict(id=key,status=status,unplaced=bool(flag)))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        token=None
        if len(rows)>size:
            key,created=rows[size-1][:2]
            token=secrets.token_hex(16)
            self._pages[token]=(expiry,tab,size,bound,initial,created,key)
            while len(self._pages)>MAX_CURSORS:
                self._pages.popitem(last=False)
        return dict(tab=tab,counts=counts,rows=listed,next=token,refresh_needed=revision!=initial)
