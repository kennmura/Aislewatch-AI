from datetime import datetime,timezone
from edge.db import stamp
from guard32.check import CheckedRestore,RestoreMismatch

def validate(rows,now):
    # Same millisecond resolution and UTC encoding as storage, without SQL's permissive date parsing.
    for (s,) in rows:
        if (type(s) is not str or len(s)!=24 or not s.isascii() or not s.endswith('Z') or s>now):
            raise RestoreMismatch('Event time is unverified')
        try:t=datetime.fromisoformat(s)
        except (ValueError,OverflowError):
            raise RestoreMismatch('Event time is unverified') from None
        if t.tzinfo!=timezone.utc or t.isoformat(timespec='milliseconds').replace('+00:00','Z')!=s:
            raise RestoreMismatch('Event time is unverified')

class GuardedTimes(CheckedRestore):
    """Only for an already isolated store copy with a trusted UTC clock."""
    def _check(self,con):
        super()._check(con)
        validate(con.execute('SELECT created_at FROM main.events'),stamp())
