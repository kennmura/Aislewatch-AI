"""Drive the private profile mount in memory with a fixed generated response."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
from fastapi import FastAPI,HTTPException
import asyncio
import httpx
from storebox17 import routes
from .sample import sample,original
from .source import group


def request(case):
    if case not in ("available","denied","capacity","busy","duplicate"):
        raise ValueError("Generated route only")
    root=sample()
    if case=="duplicate":
        root[1].set("token","p1")
    stage=[]
    def owner():
        stage.append("role")
        if case=="denied":
            raise HTTPException(403,"No access")
        return {"id":"example"}
    def capacity(db,rights):
        stage.append("budget")
        if case=="capacity":
            raise HTTPException(409,"Full")
    def provider(req):
        if req!={"kind":"onvif"}:
            raise AssertionError("No endpoints")
        stage.append("profiles")
        # The old profile reader has already returned and its transport stubs
        # have closed. Only this exact response object and its choices are used.
        return group(root,choices)

    app=FastAPI()
    routes.mount(app,owner,SimpleNamespace(open=nullcontext),None,capacity,lambda:None,None)
    async def profiles():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://fixture.invalid",trust_env=False) as client:
            return await client.post("/api/setup/video/profiles",json={"kind":"onvif"})
    slot=routes.adapter.SLOT
    busy=case=="busy"
    if busy and not slot.acquire(False):
        raise RuntimeError("Another task active")
    try:
        choices=original(root) if case in ("duplicate","available") else None
        with patch.object(routes.onvif,"profiles",provider),patch.object(routes.onvif,"post",side_effect=AssertionError), \
             patch.object(routes.adapter,"resolve",side_effect=AssertionError), \
             patch.object(routes.adapter,"read_sample",side_effect=AssertionError):
            reply=asyncio.run(profiles())
    finally:
        if busy:
            slot.release()
    return reply.status_code,reply.json(),stage
