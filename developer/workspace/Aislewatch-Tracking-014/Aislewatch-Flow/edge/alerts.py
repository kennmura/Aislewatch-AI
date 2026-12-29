"""Bounded, process-local delivery. The events table is the catch-up source."""
import asyncio
import json
from threading import Lock



class AlertHub:
    def __init__(self):
        self._lock = Lock()
        self._readers = set()

    @staticmethod
    def _deliver(queue, data):
        if queue.full():
            # Force a reconnect and a DB refresh rather than an unbounded backlog.
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(None)
        else:
            queue.put_nowait(data)

    def emit(self, data):
        """Called from camera threads only after the clip and event are committed."""
        with self._lock:
            readers = list(self._readers)
        for loop, queue in readers:
            try:
                loop.call_soon_threadsafe(self._deliver, queue, data)
            except RuntimeError:
                pass  # closed loop

    async def subscribe(self, request, user, lookup):
        from starlette.concurrency import run_in_threadpool
        queue = asyncio.Queue(maxsize=64)
        entry = (asyncio.get_running_loop(), queue)
        with self._lock:
            self._readers.add(entry)
        try:
            yield "event: ready\ndata: {}\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=10)
                    if item is None:
                        return
                except asyncio.TimeoutError:
                    item = None
                actor = await run_in_threadpool(lookup, request)
                if not actor or actor["role"] != "owner" or actor["id"] != user["id"]:
                    return
                if item is None:
                    yield ": keepalive\n\n"
                elif item.get("target", user["id"]) == user["id"]:
                    payload = {k:v for k,v in item.items() if k != "target"}
                    yield "event: alert\ndata: " + json.dumps(payload, separators=(",", ":")) + "\n\n"
        finally:
            with self._lock:
                self._readers.discard(entry)
