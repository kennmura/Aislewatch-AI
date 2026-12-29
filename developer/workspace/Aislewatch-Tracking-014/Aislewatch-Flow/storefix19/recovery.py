"""Private in-process API composition. No deployment or media acquisition path."""
from functools import partial
import inspect
import os
import re
import sqlite3
import time
from types import FunctionType

from fastapi import Depends, Request
from fastapi.responses import JSONResponse

from edge.workers import Supervisor
from edge.journey import prune
from storeguard19.guard import GuardedStorage, PendingCleanup, directory
from . import _scratch_home

MEDIA = re.compile(r"([a-f0-9]{32})\.(jpg|mp4)")
KEEP = {"/api/setup", "/api/session", "/api/login", "/api/logout", "/api/team", "/api/settings",
        "/api/audit", "/api/state", "/api/events/{key}", "/api/events/{key}/clip",
        "/api/events/{key}/poster"}


class RecoveryStorage(GuardedStorage):
    def _inventory(self, con):
        if not os.path.samestat(self._media, directory(self.media)):
            raise OSError("Changed media directory")
        pending = {r[0] for r in con.execute("SELECT event_id FROM cleanup19")}
        active = {r[0] for r in con.execute("SELECT id FROM events WHERE demo=0")}
        unknown = set()
        for path in self.media.iterdir():
            match = MEDIA.fullmatch(path.name)
            if match and match[1] not in active and match[1] not in pending:
                unknown.add(match[1])
        return pending, unknown

    def import_audited_deletions(self):
        """Only exact legacy owner-deletion receipts. Leave unidentified files untouched."""
        with self.open(True) as con:
            _, unknown = self._inventory(con)
            if unknown:
                deleted = {r[0] for r in con.execute("SELECT target FROM audit WHERE action='Deleted event'")}
                con.executemany("INSERT INTO cleanup19(event_id) VALUES (?)",
                                [(k,) for k in sorted(unknown & deleted)])

    def report(self):
        with self.open() as con:
            con.execute("BEGIN")
            pending, unknown = self._inventory(con)
        return dict(pending_events=len(pending), untracked_events=len(unknown),
                    cleanup="pending" if pending else "inspect" if unknown else "queue_empty")


class RecoverySupervisor(Supervisor):
    """Retention only. No phone thread, entitlement polling, orphan sweep or decoder."""
    def __init__(self, storage, *, period):
        super().__init__(storage)
        if self.phone.configured or not .1 <= period <= 60:
            raise RuntimeError("Offline test configuration required")
        self.period = period
        self.failure = False

    def launch(self, *args, **kwargs):
        raise RuntimeError("Media acquisition disabled")

    def startup(self):
        with self.store.open() as con:
            if con.execute("SELECT 1 FROM cameras LIMIT 1").fetchone():
                raise RuntimeError("Use an empty camera inventory")
        self.store.import_audited_deletions()
        try:
            self._expire()
        except PendingCleanup:
            pass  # The owner report is derived from the durable queue.
        self.maintenance.start()

    def _expire(self):
        try:
            self.store.purge()
        finally:
            # Pilot rows obey retention even if open files are still queued.
            with self.store.open(True) as con:
                prune(con)

    def _maintain(self):
        expiry = time.monotonic()+60
        while not self.halt.wait(self.period):
            try:
                if time.monotonic() >= expiry:
                    expiry = time.monotonic()+60
                    self._expire()
                elif self.store.pending():
                    self.store.retry()
                self.failure = False
            except PendingCleanup:
                self.failure = False
            except (OSError, sqlite3.Error, RuntimeError, ValueError):
                self.failure = True


def build(home, *, period=5):
    """Use edge.app's real route factory with local bindings. The original stays intact."""
    if _scratch_home.get() is None or _scratch_home.get() != home or home.resolve() != home:
        raise RuntimeError("Generated rehearsal directory required")
    if any(k.startswith("AISLEWATCH_") and k != "AISLEWATCH_HOME" for k in os.environ):
        raise RuntimeError("Isolate the app environment first")
    from edge.app import create_app
    def no_samples(*args, **kwargs):
        raise FileNotFoundError("Samples disabled in this fixture")
    namespace = dict(create_app.__globals__, Storage=RecoveryStorage, seed_demo=no_samples,
                     Supervisor=partial(RecoverySupervisor, period=period))
    factory = FunctionType(create_app.__code__, namespace, create_app.__name__, create_app.__defaults__)
    api = factory(home)
    # This fixture intentionally has no customer UI, external alert, upload or camera routes.
    api.router.routes[:] = [r for r in api.router.routes if getattr(r, "path", None) in KEEP]
    storage, service = api.state.storage, api.state.workers
    route, = [r for r in api.routes if r.path == "/api/events/{key}" and "DELETE" in r.methods]
    owner = inspect.signature(route.endpoint).parameters["user"].default.dependency
    if owner.__name__ != "owner":
        raise RuntimeError("Original owner dependency missing")

    @api.exception_handler(PendingCleanup)
    async def queued(request: Request, exc):
        # This condition follows a committed change. Never report physical erasure here.
        change = request.method == "DELETE" or request.url.path == "/api/settings"
        return JSONResponse(dict(ok=False, cleanup="pending", change_committed=change,
                                 detail="File removal is still pending. Check the owner cleanup status."),
                            status_code=202, headers={"Retry-After":"5"})

    def status():
        report = storage.report()
        report.update(camera_acquisition=False, delivery=False, maintenance_error=service.failure,
                      maintenance_running=service.maintenance.is_alive())
        return report

    @api.get("/api/storage/cleanup")
    def inspect_cleanup(user=Depends(owner)):
        return status()

    @api.post("/api/storage/cleanup/retry")
    def retry_cleanup(user=Depends(owner)):
        storage.retry()
        return status()

    return api
