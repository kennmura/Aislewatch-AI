"""Store-local item observations. All mutations run in the caller's write transaction.

Human decisions, visual cues and POS evidence have distinct provenance. Nothing in
this module changes a staff review, a training label or the underlying video.
"""
import hashlib
import math
import re
import time

from .db import audit, stamp


class JourneyError(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


# A hand gesture by itself has no confirmed item. Never escalate a standalone
# crossing, gesture or scene difference to an unmatched exit.
_INITIAL = {
    "hand_to_bag": ("review", "immediate", 0, None),
    "shelf_pattern": ("review", "normal", 0, None),
    "item_track": ("review", "normal", 0, None),
    "pilot_review": ("review", "normal", 0, None),
    "interaction_ml": ("review", "normal", 0, None),
    "wrist_path": ("review", "normal", 0, None),
    "handling_pattern": ("review", "immediate", 0, None),
    "hand_to_body": ("review", "immediate", 0, None),
    "body_transfer": ("review", "immediate", 1, None),
    "bag_transfer": ("review", "immediate", 1, None),
    "item_removed": ("removed", "normal", 1, None),
    "item_returned": ("closed", "normal", 0, "returned"),
    "basket_transfer": ("basket", "normal", 1, None),
}
_DEFAULT = ("observed", "normal", 0, None)

# Placement and settlement are independent. Preserve a basket observation through
# checkout and a POS void, but revoke it when staff see a later conflicting move.
# Both the inbox and the detail endpoint use this same projection of the audit log.
DISPOSITION_SQL = """CASE
    WHEN j.closed_reason='returned' THEN 'shelf'
    WHEN j.has_item=1 AND (SELECT action FROM journey_steps s
        WHERE s.event_id=j.event_id AND s.action IN
            ('item_removed','removed','basket','basket_transfer','pocket','clothing',
             'bag','returned','item_returned','paid_return','placement_unclear')
        ORDER BY s.revision DESC LIMIT 1) IN ('basket','basket_transfer') THEN 'basket'
    WHEN j.has_item=1 AND j.stage<>'closed' THEN 'pending'
    ELSE NULL END AS disposition"""


def migrate(db):
    """Add the workflow without executescript's implicit transaction commit."""
    for sql in (
        """CREATE TABLE IF NOT EXISTS journeys (
            event_id TEXT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
            stage TEXT NOT NULL CHECK(stage IN ('observed','removed','basket','review',
                         'checkout','monitoring','exit_review','closed')),
            priority TEXT NOT NULL CHECK(priority IN ('normal','immediate','high')),
            revision INTEGER NOT NULL DEFAULT 0,
            live INTEGER NOT NULL CHECK(live IN (0,1)),
            has_item INTEGER NOT NULL CHECK(has_item IN (0,1)),
            exit_seen INTEGER NOT NULL DEFAULT 0,
            closed_reason TEXT CHECK(closed_reason IN ('returned','paid')),
            payment_source TEXT CHECK(payment_source IN ('manual','pos')),
            sku TEXT, item_ref TEXT UNIQUE,
            CHECK ((sku IS NULL)=(item_ref IS NULL))
        )""",
        """CREATE TABLE IF NOT EXISTS journey_steps (
            event_id TEXT NOT NULL REFERENCES journeys(event_id) ON DELETE CASCADE,
            revision INTEGER NOT NULL, at TEXT NOT NULL, actor TEXT NOT NULL,
            action TEXT NOT NULL, stage TEXT NOT NULL, priority TEXT NOT NULL,
            PRIMARY KEY(event_id,revision)
        )""",
        """CREATE TABLE IF NOT EXISTS journey_links (
            event_id TEXT NOT NULL REFERENCES journeys(event_id) ON DELETE CASCADE,
            other_id TEXT PRIMARY KEY REFERENCES journeys(event_id) ON DELETE CASCADE,
            sync_seconds REAL NOT NULL, CHECK(event_id!=other_id)
        )""",
        "CREATE INDEX IF NOT EXISTS journey_parent ON journey_links(event_id)",
        """CREATE TABLE IF NOT EXISTS journey_lines (
            line_hash TEXT PRIMARY KEY, event_id TEXT REFERENCES journeys(event_id) ON DELETE SET NULL,
            voided INTEGER NOT NULL CHECK(voided IN (0,1)), recorded TEXT NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS journey_line_event ON journey_lines(event_id)",
        "CREATE UNIQUE INDEX IF NOT EXISTS journey_one_active ON journey_lines(event_id) WHERE voided=0",
        # Keep surviving views coherent when a linked clip is deleted or purged.
        """CREATE TRIGGER IF NOT EXISTS journey_detach BEFORE DELETE ON journeys
        BEGIN
            UPDATE journeys SET revision=revision+1 WHERE event_id IN (
                SELECT other_id FROM journey_links WHERE event_id=OLD.event_id
                UNION SELECT event_id FROM journey_links WHERE other_id=OLD.event_id);
            INSERT INTO journey_steps(event_id,revision,at,actor,action,stage,priority)
                SELECT event_id,revision,strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                       'System','clip_removed',stage,priority FROM journeys WHERE event_id IN (
                SELECT other_id FROM journey_links WHERE event_id=OLD.event_id
                UNION SELECT event_id FROM journey_links WHERE other_id=OLD.event_id);
        END""",
    ):
        db.execute(sql)
    # An older recording can still be reviewed. Missing camera metadata never
    # enables outbound notifications. Backfill emits no notifications.
    for row in db.execute("""SELECT e.id,e.kind,e.created_at,COALESCE(c.live,0) AS live
                             FROM events e LEFT JOIN cameras c ON c.id=e.camera_id
                             LEFT JOIN journeys j ON j.event_id=e.id
                             WHERE e.demo=0 AND j.event_id IS NULL"""):
        start(db, row["id"], row["kind"], row["live"], row["created_at"])
    prune(db)


def prune(db):
    """Keep only de-linked line fingerprints for the audit replay window."""
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pilot_runs'").fetchone():
        db.execute("DELETE FROM pilot_runs WHERE created_at<?",(retention_cutoff(db),))
    db.execute("DELETE FROM journey_lines WHERE event_id IS NULL AND recorded<?",
               (stamp(time.time()-90*86400),))


def start(db, eid, kind, live, when):
    stage, priority, item, reason = _INITIAL.get(kind, _DEFAULT)
    cur = db.execute("""INSERT INTO journeys(event_id,stage,priority,live,has_item,closed_reason)
        SELECT id,?,?,?,?,? FROM events WHERE id=? AND demo=0
        ON CONFLICT(event_id) DO NOTHING""", (stage, priority, int(bool(live)), item, reason, eid))
    if cur.rowcount:
        db.execute("INSERT INTO journey_steps VALUES(?,0,?,'Detector',?,?,?)",
                   (eid, when, kind, stage, priority))


def retention_cutoff(db):
    days = db.execute("SELECT retention_days FROM settings WHERE singleton=1").fetchone()[0]
    return stamp(time.time()-days*86400)


def _row(db, eid):
    row = db.execute(f"""SELECT j.*,e.camera_id,e.duration,{DISPOSITION_SQL},
                      EXISTS(SELECT 1 FROM journey_lines WHERE event_id=j.event_id) AS has_lines,
                      (SELECT event_id FROM journey_links WHERE other_id=j.event_id) AS linked_to
                      FROM journeys j JOIN events e ON e.id=j.event_id
                      WHERE j.event_id=? AND e.demo=0 AND e.created_at>=?""",
                     (eid,retention_cutoff(db))).fetchone()
    if not row:
        raise JourneyError(404, "Event unavailable or expired.")
    return dict(row)


def _actions(row, linked):
    if row["linked_to"]:
        return []
    stage = row["stage"]
    actions = []
    if stage == "closed":
        if row["payment_source"] != "pos":
            actions.append("reopen")
    elif not row["has_item"]:
        actions += ["removed", "returned"]
    else:
        if stage == "exit_review":
            actions.append("reopen")
        else:
            if row["disposition"] != "basket":
                actions.append("basket")
            else:
                actions.append("placement_unclear")
            if stage in ("removed", "basket"):
                actions += ["pocket", "clothing", "bag"]
            if stage != "checkout":
                actions.append("checkout")
            if stage != "monitoring":
                actions.append("unclear")
            actions.append("exit")
        actions += ["paid", "returned"]
    if row["has_item"] and stage != "closed" and not row["sku"]:
        actions.append("bind")
    elif row["sku"] and not row["has_lines"] and stage != "closed":
        actions.append("unbind")
    actions.append("link")
    if linked:
        actions.append("unlink")
    return actions


def describe(db, eid):
    row = _row(db,eid)
    links = [dict(r) for r in db.execute("""SELECT l.other_id AS event_id,e.camera_name,l.sync_seconds
             FROM journey_links l JOIN events e ON e.id=l.other_id
             WHERE l.event_id=? AND e.demo=0 AND e.created_at>=? ORDER BY e.camera_name,e.id""",
             (eid,retention_cutoff(db)))]
    steps = [dict(r) for r in db.execute("""SELECT at,actor,action,stage,priority,revision
              FROM journey_steps WHERE event_id=? ORDER BY revision DESC LIMIT 100""", (eid,))]
    for key in ("live", "exit_seen", "has_item", "has_lines"):
        row[key] = bool(row[key])
    row.update(actions=_actions(row,links), timeline=steps[::-1], links=links)
    return row


def _code(value, name, limit=64):
    if not isinstance(value,str) or not 1 <= len(value) <= limit or not re.fullmatch(
            r"[A-Za-z0-9._:-]+", value):
        raise JourneyError(422, f"Use a valid {name} of up to {limit} letters, digits or . _ : -")
    return value


def _write(db, row, action, actor, **updates):
    before = row["priority"]
    row.update(updates)
    cur = db.execute("""UPDATE journeys SET stage=:stage, priority=:priority, revision=revision+1,
        has_item=:has_item, exit_seen=:exit_seen, closed_reason=:closed_reason,
        payment_source=:payment_source, sku=:sku, item_ref=:item_ref
        WHERE event_id=:event_id AND revision=:revision""", row)
    if not cur.rowcount:
        raise JourneyError(409, "Journey changed. Reload to continue.")
    db.execute("INSERT INTO journey_steps VALUES(?,?,?,?,?,?,?)",
               (row["event_id"], row["revision"]+1, stamp(), actor, action, row["stage"], row["priority"]))
    audit(db, actor, "Journey " + action, row["event_id"])
    return bool(row["live"] and before != row["priority"] and row["priority"] in ("immediate","high"))


def _link(db, row, action, actor, fields):
    target = _row(db, _code(fields.get("other_id"), "event ID"))
    eid, oid = row["event_id"], target["event_id"]
    if action == "unlink":
        if target["linked_to"] != eid:
            raise JourneyError(409, "Choose a linked clip.")
        db.execute("DELETE FROM journey_links WHERE other_id=?", (oid,))
        _write(db,target,"unlinked",actor)
        return
    if row["camera_id"] == target["camera_id"] or row["live"] != target["live"]:
        raise JourneyError(409, "Choose a different camera of the same source type.")
    # A manual angle link must not collapse distinct physical markers, even
    # if the primary itself has no marker. Older standalone stores lack tags.
    if "tag_id" in {c[1] for c in db.execute("PRAGMA table_info(events)")}:
        tags = db.execute("""SELECT count(DISTINCT tag_id) FROM events WHERE id IN (?,?)
                          OR id IN (SELECT other_id FROM journey_links WHERE event_id=?)""",
                          (eid,oid,eid)).fetchone()[0]
        if tags > 1:
            raise JourneyError(409, "These views identify different item markers.")
    # Save time is only a coarse plausibility check for live cameras.
    # Imported recordings can be analyzed hours apart.
    if row["live"]:
        elapsed = db.execute("""SELECT abs(julianday(a.created_at)-julianday(b.created_at))*86400
            FROM events a, events b WHERE a.id=? AND b.id=?""", (eid,oid)).fetchone()[0]
        if elapsed is None or elapsed > 45.001:
            raise JourneyError(409, "Live clips were saved too far apart to synchronize.")
    # Resolve angles with their own item binding, decisions or links separately.
    if target["linked_to"] or target["item_ref"] or db.execute(
            """SELECT 1 FROM journey_links WHERE event_id=?
               UNION ALL SELECT 1 FROM journey_steps WHERE event_id=? AND revision>0
               AND action NOT IN ('linked','unlinked','clip_removed') LIMIT 1""", (oid,oid)).fetchone():
        raise JourneyError(409, "The selected clip already has its own workflow or link.")
    if db.execute("""SELECT 1 FROM journey_links l JOIN events e ON e.id=l.other_id
                    WHERE l.event_id=? AND e.camera_id=?""", (eid,target["camera_id"])).fetchone():
        raise JourneyError(409, "A view from this camera is already linked.")
    delta = fields.get("sync_seconds", 0)
    if type(delta) not in (int,float) or not -3600 <= delta <= 3600 or not math.isfinite(delta):
        raise JourneyError(422, "Use a finite time offset.")
    # t_other = t_primary + delta. Never silently align by saved timestamps.
    overlap = min(row["duration"],target["duration"]-delta)-max(0,-delta)
    if overlap < .2 - 1e-6:
        raise JourneyError(422, "The clips must overlap by at least one sample.")
    db.execute("INSERT INTO journey_links VALUES(?,?,?)", (eid,oid,delta))
    _write(db,target,"linked",actor)


def change(db, eid, action, actor, revision, **fields):
    """Apply a human observation. Actor and role must come from a trusted session."""
    row = _row(db,eid)
    if type(revision) is not int or revision != row["revision"]:
        raise JourneyError(409, "Journey changed. Reload to continue.")
    linked = db.execute("SELECT 1 FROM journey_links WHERE event_id=?", (eid,)).fetchone()
    if action not in _actions(row,linked):
        raise JourneyError(409, "This action is unavailable at the current stage.")
    keys = {"bind":{"sku","item_ref"}, "link":{"other_id","sync_seconds"}, "unlink":{"other_id"}}
    fields = {k:v for k,v in fields.items() if v is not None}
    if set(fields) - keys.get(action,set()):
        raise JourneyError(422, "Unexpected fields for this action.")
    updates = {}
    if action == "bind":
        sku = _code(fields.get("sku"), "SKU")
        ref = _code(fields.get("item_ref"), "item reference")
        if db.execute("SELECT 1 FROM journeys WHERE item_ref=?", (ref,)).fetchone():
            raise JourneyError(409, "This item reference is already in use.")
        updates.update(sku=sku, item_ref=ref)
    elif action == "unbind":
        updates.update(sku=None,item_ref=None)
    elif action in ("link","unlink"):
        _link(db,row,action,actor,fields)
    elif action == "removed":
        updates.update(stage="removed", has_item=1)
    elif action in ("pocket","bag","clothing"):
        updates.update(stage="review", priority="immediate")
    elif action == "basket":
        # Later confirmation of a basket placement need not undo checkout.
        updates.update(stage=row["stage"] if row["stage"] in ("checkout","monitoring") else "basket",
                       priority="normal")
    elif action == "placement_unclear":
        updates.update(stage="removed" if row["stage"]=="basket" else row["stage"])
    elif action in ("checkout","unclear"):
        updates.update(stage="monitoring" if action=="unclear" else action, priority="normal")
    elif action == "exit":
        updates.update(stage="exit_review", priority="high", exit_seen=1)
    elif action in ("paid","returned"):
        updates.update(stage="closed", priority="normal", closed_reason=action,
                       payment_source="manual" if action=="paid" else None)
    elif action == "reopen":
        # Correct a mistaken exit explicitly. Reopening a mistaken payment
        # after an exit restores the original review, never conceals it.
        exit_seen = row["exit_seen"] and row["stage"]=="closed"
        updates.update(stage="exit_review" if exit_seen else ("monitoring" if row["has_item"] else "observed"),
                       priority="high" if exit_seen else "normal", exit_seen=int(exit_seen),
                       payment_source=None, closed_reason=None)
    urgent = _write(db,row,action,actor,**updates)
    return dict(describe(db,eid),alert=urgent)


def settled_sighting(db, eid, action, actor):
    """Observe an exact unit after settlement without reopening a paid journey.

    If the register later reverses the payment, preserve whether the unit has
    exited or been put back rather than reviving a superseded observation.
    """
    row = _row(db,eid)
    if row["closed_reason"] == "paid" and not row["linked_to"]:
        if action == "exit" and row["live"] and not row["exit_seen"]:
            _write(db,row,"paid_exit",actor,exit_seen=1)
        elif action == "returned":
            _write(db,row,"paid_return",actor,closed_reason="returned",exit_seen=0)
        elif action == "basket" and not row["exit_seen"] and row["disposition"] != "basket":
            _write(db,row,"basket",actor)
    return describe(db,eid)


def pos(db, action, actor, *, sku, item_ref, line_id):
    """A trusted, final payment or void for one explicitly bound unit."""
    if action not in ("paid","void"):
        raise JourneyError(422, "Expected paid or void.")
    _code(sku,"SKU")
    _code(item_ref,"item reference")
    line = hashlib.sha256(_code(line_id,"line ID",96).encode("ascii")).hexdigest()
    hit = db.execute("SELECT event_id FROM journeys WHERE item_ref=? AND sku=?", (item_ref,sku)).fetchone()
    if not hit:
        raise JourneyError(404, "No exact retained item match. Reconcile manually.")
    eid = hit["event_id"]
    row = _row(db,eid)
    if not row["live"] or row["linked_to"] or not row["has_item"]:
        raise JourneyError(409, "Only live, primary items can receive POS updates.")
    prior = db.execute("SELECT event_id,voided FROM journey_lines WHERE line_hash=?", (line,)).fetchone()
    if prior:
        if prior["event_id"] != eid:
            raise JourneyError(409, "Line already used. Verify the transaction.")
        if prior["voided"] or action == "paid":
            return dict(describe(db,eid),replayed=True,alert=False)
    updates = {}
    if action == "paid":
        if row["closed_reason"] == "returned" or row["payment_source"]=="pos":
            raise JourneyError(409, "This journey is already resolved. Check the line.")
        updates.update(stage="closed", priority="normal", closed_reason="paid", payment_source="pos")
    elif prior and row["closed_reason"] == "returned":
        # Voiding the sale cannot undo evidence of a subsequent shelf return.
        updates.update(payment_source=None)
    elif prior:
        updates.update(stage="exit_review" if row["exit_seen"] else "monitoring",
                       priority="high" if row["exit_seen"] else "normal",
                       closed_reason=None, payment_source=None)
    # A void arriving first creates a canceled line. A late payment replay of
    # this line cannot close the journey or undo a subsequent replacement.
    if prior:
        db.execute("UPDATE journey_lines SET voided=1,recorded=? WHERE line_hash=?", (stamp(),line))
    else:
        db.execute("INSERT INTO journey_lines VALUES(?,?,?,?)", (line,eid,int(action=="void"),stamp()))
    urgent = _write(db,row,"pos_"+action,actor,**updates)
    return dict(describe(db,eid),alert=urgent,replayed=False)
