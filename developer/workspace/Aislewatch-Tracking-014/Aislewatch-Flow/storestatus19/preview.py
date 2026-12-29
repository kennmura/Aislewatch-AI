"""Serve a narrow cleanup panel on an already restricted ephemeral API."""
from pathlib import Path
import inspect
import re

from fastapi import Depends
from fastapi.responses import FileResponse
from storefix19.recovery import build

HERE = Path(__file__).resolve().parent


def receipts(store):
    """Opaque status only. A queue count is never a deletion receipt."""
    result = []
    with store.open() as con:
        con.execute("BEGIN")
        rows = con.execute("""SELECT a.id, a.created_at, a.target,
                    EXISTS(SELECT 1 FROM events e WHERE e.id=a.target) AS active,
                    EXISTS(SELECT 1 FROM cleanup19 q WHERE q.event_id=a.target) AS pending
                    FROM audit a WHERE a.action='Deleted event'
                    ORDER BY a.id DESC LIMIT 20""").fetchall()
        for row in rows:
            key = row["target"]
            state = "inspect"
            if not row["active"] and re.fullmatch("[a-f0-9]{32}", key):
                if row["pending"]:
                    state = "pending"
                else:
                    try:
                        if not any(store._regular(store.media/(key+suffix)) for suffix in (".jpg",".mp4")):
                            state = "absent"
                    except OSError:
                        pass
            result.append(dict(request=row["id"], requested=row["created_at"], state=state))
    return result


def panel(home, period=5):
    # build() requires an active temporary rehearsal directory and an empty camera inventory.
    api = build(home, period=period)
    status, = [r for r in api.routes if r.path=="/api/storage/cleanup"]
    owner = inspect.signature(status.endpoint).parameters["user"].default.dependency
    if owner.__name__ != "owner":
        raise RuntimeError("No owner guard")

    @api.get("/api/storage/history")
    def history(user=Depends(owner)):
        return receipts(api.state.storage)

    @api.get("/")
    async def main():
        return FileResponse(HERE/"index.html",media_type="text/html")

    @api.get("/panel.js")
    async def js():
        return FileResponse(HERE/"panel.js",media_type="text/javascript")

    @api.get("/panel.css")
    async def style():
        return FileResponse(HERE/"panel.css",media_type="text/css")

    return api
